"""Prepare and standardize the IBM/mt-rag-benchmark dataset for low-coupling team use.

Generates frozen, unified artifacts under `data/processed/`:
  - `data/processed/<domain>/conversations.jsonl`
  - `data/processed/<domain>/qrels.json`        (passage-level relevance judgments)
  - `data/processed/<domain>/qrels_doc.json`    (document-level relevance judgments for Chunk Size experiments)
  - `data/processed/<domain>/corpus_passages.jsonl`
  - `data/processed/<domain>/corpus_documents.jsonl` (when --include-documents is set)
  - `data/processed/all/conversations.jsonl`, `qrels.json`, `qrels_doc.json`
  - `data/processed/smoke_govt/` (compact 2-conversation subset + 2,000-passage corpus for fast local debugging)

Usage:
    python -m src.data.prepare_mtrag --raw-dir data/raw/mt-rag-benchmark --out-dir data/processed
    python -m src.data.prepare_mtrag --domains govt --smoke-only
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.io_utils import write_json, write_jsonl
from src.schemas import ConversationTask

ALL_DOMAINS: Tuple[str, ...] = ("clapnq", "cloud", "fiqa", "govt")
OFFSET_SUFFIX_RE = re.compile(r"-\d+-\d+$")
USER_PREFIX_RE = re.compile(r"^\s*\|user\|\s*:\s*")


def passage_id_to_doc_id(passage_id: str) -> str:
    """Map an MTRAG passage_id (e.g. `doc123-0-512`) back to its parent `doc_id`."""
    return OFFSET_SUFFIX_RE.sub("", passage_id)


def infer_domain_from_collection(collection: str) -> str:
    col = (collection or "").lower()
    for dom in ALL_DOMAINS:
        if dom in col:
            return dom
    if "ibmcloud" in col:
        return "cloud"
    raise ValueError(f"Cannot infer domain from Collection='{collection}'")


def _clean_user_prefix(text: str) -> str:
    return USER_PREFIX_RE.sub("", text or "").strip()


def _load_qrels(raw_dir: Path, domain: str) -> Dict[str, Dict[str, int]]:
    qrels_path = raw_dir / "mtrag-human" / "retrieval_tasks" / domain / "qrels" / "dev.tsv"
    qrels: Dict[str, Dict[str, int]] = collections.defaultdict(dict)
    if not qrels_path.exists():
        return {}
    with qrels_path.open("r", encoding="utf-8") as f:
        header = next(f, None)
        if header is None:
            return {}
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, cid, score = parts[0], parts[1], int(float(parts[2]))
            if score > 0:
                qrels[qid][cid] = score
    return dict(qrels)


def _load_official_rewrites(raw_dir: Path, domain: str) -> Dict[str, str]:
    path = raw_dir / "mtrag-human" / "retrieval_tasks" / domain / f"{domain}_rewrite.jsonl"
    rewrites: Dict[str, str] = {}
    if not path.exists():
        return rewrites
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = rec.get("_id")
            if qid:
                rewrites[qid] = _clean_user_prefix(rec.get("text", ""))
    return rewrites


def _build_doc_qrels(qrels: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, int]]:
    doc_qrels: Dict[str, Dict[str, int]] = {}
    for qid, pid_map in qrels.items():
        dmap: Dict[str, int] = {}
        for pid, score in pid_map.items():
            did = passage_id_to_doc_id(pid)
            dmap[did] = max(dmap.get(did, 0), score)
        doc_qrels[qid] = dmap
    return doc_qrels


def _extract_zip_jsonl(zip_path: Path) -> Tuple[zipfile.ZipFile, str]:
    zf = zipfile.ZipFile(zip_path, "r")
    candidates = [
        n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX")
    ]
    if not candidates:
        zf.close()
        raise FileNotFoundError(f"No .jsonl found inside {zip_path}")
    return zf, candidates[0]


def export_passage_corpus(raw_dir: Path, domain: str, out_path: Path) -> int:
    zip_path = raw_dir / "corpora" / "passage_level" / f"{domain}.jsonl.zip"
    zf, member = _extract_zip_jsonl(zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zf, zf.open(member, "r") as src, out_path.open("w", encoding="utf-8") as dst:
        for raw_line in src:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = str(rec.get("_id") or rec.get("id") or "")
            if not pid:
                continue
            normalized = {
                "passage_id": pid,
                "doc_id": passage_id_to_doc_id(pid),
                "domain": domain,
                "title": (rec.get("title") or "").strip(),
                "text": (rec.get("text") or "").strip(),
                "url": (rec.get("url") or "").strip(),
            }
            dst.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_document_corpus(raw_dir: Path, domain: str, out_path: Path) -> int:
    zip_path = raw_dir / "corpora" / "document_level" / f"{domain}.jsonl.zip"
    zf, member = _extract_zip_jsonl(zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zf, zf.open(member, "r") as src, out_path.open("w", encoding="utf-8") as dst:
        for raw_line in src:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            did = str(rec.get("document_id") or rec.get("_id") or rec.get("id") or "")
            if not did:
                continue
            normalized = {
                "doc_id": did,
                "domain": domain,
                "title": (rec.get("title") or "").strip(),
                "text": (rec.get("text") or "").strip(),
                "url": (rec.get("url") or "").strip(),
            }
            dst.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_mtrag_tasks(
    raw_dir: Path, domains: Sequence[str]
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Dict[str, int]]]]:
    ref_path = raw_dir / "mtrag-human" / "generation_tasks" / "reference.jsonl"
    if not ref_path.exists():
        raise FileNotFoundError(f"MTRAG reference file not found: {ref_path}")

    qrels_by_domain = {d: _load_qrels(raw_dir, d) for d in domains}
    rewrites_by_domain = {d: _load_official_rewrites(raw_dir, d) for d in domains}
    tasks_by_domain: Dict[str, List[Dict[str, Any]]] = {d: [] for d in domains}

    with ref_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            domain = infer_domain_from_collection(rec.get("Collection", ""))
            if domain not in tasks_by_domain:
                continue

            task_id = str(rec["task_id"])
            conv_id = str(rec["conversation_id"])
            turn_id = int(rec["turn"])

            raw_inputs = rec.get("input", [])
            if not raw_inputs:
                continue

            # All turns before the final user utterance form the dialogue history
            history: List[Dict[str, str]] = []
            for item in raw_inputs[:-1]:
                speaker = (item.get("speaker") or "").lower()
                role = "user" if speaker == "user" else "assistant"
                history.append({"role": role, "text": (item.get("text") or "").strip()})

            current_query = (raw_inputs[-1].get("text") or "").strip()

            gold_answers = [
                (t.get("text") or "").strip()
                for t in rec.get("targets", [])
                if (t.get("text") or "").strip()
            ]

            qrel_pids = list(qrels_by_domain[domain].get(task_id, {}).keys())
            if not qrel_pids:
                # Fallback to reference contexts if present
                qrel_pids = [
                    str(c.get("document_id"))
                    for c in rec.get("contexts", [])
                    if c.get("document_id")
                ]
            gold_doc_ids = sorted({passage_id_to_doc_id(pid) for pid in qrel_pids})

            answerability_list = rec.get("Answerability") or []
            question_type_list = rec.get("Question Type") or []
            multi_turn_list = rec.get("Multi-Turn") or []

            task = ConversationTask(
                task_id=task_id,
                conv_id=conv_id,
                turn_id=turn_id,
                domain=domain,
                history=history,
                current_query=current_query,
                gold_answers=gold_answers,
                gold_passage_ids=qrel_pids,
                gold_doc_ids=gold_doc_ids,
                metadata={
                    "answerability": answerability_list[0] if answerability_list else "UNKNOWN",
                    "question_types": question_type_list,
                    "multi_turn_types": multi_turn_list,
                    "collection": rec.get("Collection", ""),
                    "official_rewrite": rewrites_by_domain[domain].get(task_id, ""),
                },
            )
            tasks_by_domain[domain].append(task.to_dict())

    for d in domains:
        tasks_by_domain[d].sort(key=lambda x: (x["conv_id"], x["turn_id"]))

    return tasks_by_domain, qrels_by_domain


def build_smoke_subset(
    domain_tasks: List[Dict[str, Any]],
    domain_qrels: Dict[str, Dict[str, int]],
    full_passage_corpus_path: Path,
    out_dir: Path,
    num_conversations: int = 2,
    num_distractors: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Create a compact, deterministic subset (gold passages + distractors) for fast local API debugging."""
    by_conv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in domain_tasks:
        by_conv[t["conv_id"]].append(t)

    # Prefer rich multi-turn conversations with at least 4 answerable turns
    eligible_convs = [
        (cid, turns)
        for cid, turns in sorted(by_conv.items())
        if len(turns) >= 4
        and sum(1 for t in turns if t["task_id"] in domain_qrels) >= 4
    ]
    selected_convs = eligible_convs[:num_conversations]
    smoke_tasks: List[Dict[str, Any]] = []
    for _, turns in selected_convs:
        smoke_tasks.extend(turns)

    smoke_task_ids = {t["task_id"] for t in smoke_tasks}
    smoke_qrels = {
        tid: pids for tid, pids in domain_qrels.items() if tid in smoke_task_ids
    }
    smoke_doc_qrels = _build_doc_qrels(smoke_qrels)

    gold_pids: Set[str] = set()
    for pids in smoke_qrels.values():
        gold_pids.update(pids.keys())

    # Reservoir-sample distractors while guaranteeing 100% of gold passages are included
    rng = random.Random(seed)
    gold_records: List[Dict[str, Any]] = []
    distractors: List[Dict[str, Any]] = []
    seen_non_gold = 0

    with full_passage_corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            pid = rec["passage_id"]
            if pid in gold_pids:
                gold_records.append(rec)
            else:
                seen_non_gold += 1
                if len(distractors) < num_distractors:
                    distractors.append(rec)
                else:
                    j = rng.randint(0, seen_non_gold - 1)
                    if j < num_distractors:
                        distractors[j] = rec

    smoke_corpus = gold_records + distractors
    rng.shuffle(smoke_corpus)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "conversations.jsonl", smoke_tasks)
    write_json(out_dir / "qrels.json", smoke_qrels)
    write_json(out_dir / "qrels_doc.json", smoke_doc_qrels)
    write_jsonl(out_dir / "corpus_passages.jsonl", smoke_corpus)

    return {
        "num_conversations": len(selected_convs),
        "num_tasks": len(smoke_tasks),
        "num_qrel_tasks": len(smoke_qrels),
        "num_gold_passages": len(gold_records),
        "num_corpus_passages": len(smoke_corpus),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standardize IBM/mt-rag-benchmark into frozen JSONL datasets."
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw/mt-rag-benchmark",
        help="Path to cloned IBM/mt-rag-benchmark repo.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed",
        help="Output directory for standardized frozen data.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(ALL_DOMAINS),
        choices=list(ALL_DOMAINS),
        help="Domains to process (default: all 4 domains).",
    )
    parser.add_argument(
        "--skip-corpus",
        action="store_true",
        help="Skip extracting passage/document corpora (only regenerate tasks & qrels).",
    )
    parser.add_argument(
        "--include-documents",
        action="store_true",
        help="Also extract document_level corpora (needed by Member C for Chunk Size experiments).",
    )
    parser.add_argument(
        "--smoke-domain",
        default="govt",
        choices=list(ALL_DOMAINS),
        help="Domain used to build the compact local debugging subset.",
    )
    parser.add_argument(
        "--smoke-convs",
        type=int,
        default=2,
        help="Number of conversations in smoke subset.",
    )
    parser.add_argument(
        "--smoke-distractors",
        type=int,
        default=2000,
        help="Number of distractor passages in smoke subset.",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print(f"[prepare_mtrag] Parsing MTRAG tasks from {raw_dir} for domains={args.domains}...")
    tasks_by_domain, qrels_by_domain = parse_mtrag_tasks(raw_dir, args.domains)

    stats: Dict[str, Any] = {"domains": {}}
    all_tasks: List[Dict[str, Any]] = []
    all_qrels: Dict[str, Dict[str, int]] = {}
    all_doc_qrels: Dict[str, Dict[str, int]] = {}

    for domain in args.domains:
        dom_dir = out_dir / domain
        dom_dir.mkdir(parents=True, exist_ok=True)
        tasks = tasks_by_domain[domain]
        qrels = qrels_by_domain[domain]
        doc_qrels = _build_doc_qrels(qrels)

        write_jsonl(dom_dir / "conversations.jsonl", tasks)
        write_json(dom_dir / "qrels.json", qrels)
        write_json(dom_dir / "qrels_doc.json", doc_qrels)

        all_tasks.extend(tasks)
        all_qrels.update(qrels)
        all_doc_qrels.update(doc_qrels)

        passage_count: Optional[int] = None
        doc_count: Optional[int] = None
        if not args.skip_corpus:
            print(f"[prepare_mtrag] Extracting passage corpus for '{domain}'...")
            passage_count = export_passage_corpus(
                raw_dir, domain, dom_dir / "corpus_passages.jsonl"
            )
            if args.include_documents:
                print(f"[prepare_mtrag] Extracting document corpus for '{domain}'...")
                doc_count = export_document_corpus(
                    raw_dir, domain, dom_dir / "corpus_documents.jsonl"
                )

        ans_dist = collections.Counter(t["metadata"]["answerability"] for t in tasks)
        conv_ids = {t["conv_id"] for t in tasks}
        stats["domains"][domain] = {
            "num_conversations": len(conv_ids),
            "num_tasks": len(tasks),
            "num_qrel_tasks": len(qrels),
            "answerability": dict(ans_dist),
            "num_passages": passage_count,
            "num_documents": doc_count,
        }
        print(
            f"  -> [{domain}] convs={len(conv_ids)}, tasks={len(tasks)}, "
            f"qrels={len(qrels)}, passages={passage_count}, docs={doc_count}"
        )

    # Combined 'all' directory (tasks + qrels; retrievers can index per-domain corpora by domain field!)
    all_dir = out_dir / "all"
    all_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(all_dir / "conversations.jsonl", all_tasks)
    write_json(all_dir / "qrels.json", all_qrels)
    write_json(all_dir / "qrels_doc.json", all_doc_qrels)
    stats["all"] = {
        "num_conversations": len({t["conv_id"] for t in all_tasks}),
        "num_tasks": len(all_tasks),
        "num_qrel_tasks": len(all_qrels),
    }

    # Build compact smoke subset for fast local debugging
    smoke_corpus_src = out_dir / args.smoke_domain / "corpus_passages.jsonl"
    if args.smoke_domain in tasks_by_domain and smoke_corpus_src.exists():
        smoke_dir = out_dir / f"smoke_{args.smoke_domain}"
        print(f"[prepare_mtrag] Building compact smoke subset at {smoke_dir}...")
        smoke_stats = build_smoke_subset(
            tasks_by_domain[args.smoke_domain],
            qrels_by_domain[args.smoke_domain],
            smoke_corpus_src,
            smoke_dir,
            num_conversations=args.smoke_convs,
            num_distractors=args.smoke_distractors,
        )
        stats[f"smoke_{args.smoke_domain}"] = smoke_stats
        print(f"  -> [smoke_{args.smoke_domain}] {smoke_stats}")

    write_json(out_dir / "dataset_stats.json", stats)
    print(f"[prepare_mtrag] Done! Summary written to {out_dir / 'dataset_stats.json'}")


if __name__ == "__main__":
    main()
