"""Pilot Study diagnostic script for ED-CQR motivation on MT-RAG.

Quantifies two structural failure modes in existing conversational query rewriting:
1. Retrieval Stagnation Rate (旧文档粘滞率):
   Among multi-turn tasks (turn_id >= 2) where the gold documents/passages shift
   compared to turn t-1, how often does the baseline retriever still rank stale
   passages/documents from turn t-1 inside Top-1 / Top-3 / Top-5?
2. Cross-Turn Corpus-Anchor Gap Rate (跨轮术语缺口率):
   Among multi-turn tasks where standard rewriting misses gold passages in Top-5
   (or misses at Top-1), how often do key missing terms/entities from the gold
   passages already appear in turn t-1's retrieved passages D_{t-1}, while being
   absent from the compressed assistant answer a_{t-1} and rewritten query?

Usage:
    python -m src.evaluator.pilot_study \
        --conversations data/processed/all/conversations.jsonl \
        --qrels data/processed/all/qrels.json \
        --qrels-doc data/processed/all/qrels_doc.json \
        --retrieved results/full/retrieved_bge_large_llm_rewrite_top5.jsonl \
        --queries results/full/queries_llm_rewrite.jsonl \
        --data-root data/processed \
        --output results/full/pilot_study_llm_rewrite.json
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.io_utils import iter_jsonl, read_json, read_jsonl, write_json

STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "once",
    "here", "there", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "don", "should", "now", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "would",
    "could", "may", "might", "must", "shall", "it", "its", "this", "that",
    "these", "those", "they", "them", "their", "he", "him", "his", "she", "her",
    "we", "us", "our", "you", "your", "i", "me", "my", "what", "which", "who",
    "whom", "also", "as", "of", "one", "two", "three", "many", "much", "well",
    "however", "still", "even", "new", "used", "using", "use", "make", "made",
    "like", "get", "see", "time", "year", "years", "first", "part", "way",
    "based", "include", "including", "provide", "provided", "information",
}

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*|[A-Z]{2,}[0-9]*)\b")


def extract_salient_terms(text: str) -> Set[str]:
    terms: Set[str] = set()
    for tok in TOKEN_RE.findall(text or ""):
        low = tok.lower().strip("-_")
        if len(low) >= 4 and low not in STOPWORDS:
            terms.add(low)
    return terms


def extract_entity_phrases(text: str) -> Set[str]:
    entities: Set[str] = set()
    for match in ENTITY_RE.findall(text or ""):
        norm = match.strip().lower()
        if len(norm) >= 3 and norm not in STOPWORDS:
            entities.add(norm)
    return entities


def load_gold_passage_texts(
    data_root: Path,
    needed_by_domain: Dict[str, Set[str]],
) -> Dict[str, str]:
    """Load passage title + text only for needed passage_ids to stay fast and light."""
    texts: Dict[str, str] = {}
    for dom, pids in needed_by_domain.items():
        if not pids:
            continue
        corpus_path = data_root / dom / "corpus_passages.jsonl"
        if not corpus_path.exists():
            continue
        remaining = set(pids)
        for rec in iter_jsonl(corpus_path):
            pid = rec.get("passage_id", "")
            if pid in remaining:
                title = (rec.get("title") or "").strip()
                text = (rec.get("text") or "").strip()
                texts[pid] = f"{title}\n{text}".strip() if title else text
                remaining.remove(pid)
                if not remaining:
                    break
    return texts


def run_pilot_study(
    conversations: List[Dict[str, Any]],
    qrels: Dict[str, Dict[str, int]],
    qrels_doc: Optional[Dict[str, Dict[str, int]]],
    retrieved_records: List[Dict[str, Any]],
    query_records: Optional[List[Dict[str, Any]]] = None,
    data_root: Optional[Path] = None,
) -> Dict[str, Any]:
    ret_map = {r["task_id"]: r for r in retrieved_records}
    query_map = {r["task_id"]: r for r in (query_records or [])}

    # Group tasks by conv_id ordered by turn_id
    by_conv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for task in conversations:
        by_conv[task["conv_id"]].append(task)
    for conv_tasks in by_conv.values():
        conv_tasks.sort(key=lambda x: int(x["turn_id"]))

    # Collect needed gold passage texts if data_root is available
    needed_by_domain: Dict[str, Set[str]] = collections.defaultdict(set)
    if data_root is not None:
        for task in conversations:
            tid = task["task_id"]
            dom = task["domain"]
            for pid, score in qrels.get(tid, {}).items():
                if score > 0:
                    needed_by_domain[dom].add(pid)
    gold_texts = load_gold_passage_texts(data_root, needed_by_domain) if data_root else {}

    # Counters
    total_multi_turn_with_qrels = 0
    # Passage-level shift: gold passages at t contain at least one NEW passage not in gold_{t-1}
    # Strict shift: gold passages at t are completely disjoint from gold_{t-1} (or prev retrieved)
    strict_doc_shift_turns = 0
    strict_doc_stale_in_top1 = 0
    strict_doc_stale_in_top3 = 0
    strict_doc_stale_in_top5 = 0
    strict_doc_prev_gold_in_top3 = 0

    strict_passage_shift_turns = 0
    strict_passage_stale_in_top1 = 0
    strict_passage_stale_in_top3 = 0
    strict_passage_stale_in_top5 = 0
    strict_passage_stale_caused_top1_miss = 0

    new_info_passage_turns = 0
    new_info_stale_in_top1 = 0
    new_info_stale_in_top3 = 0
    new_info_stale_in_top5 = 0

    # Breakdown by multi_turn_types
    shift_by_mt_type: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {"total": 0, "strict_passage_shift": 0, "stale_in_top3": 0, "hit5_miss": 0}
    )

    # Corpus-anchor gap counters (on turns where baseline fails Hit@1 or Hit@5)
    failed_top1_turns = 0
    failed_top1_has_anchor_in_prev_d_not_a = 0
    failed_top1_has_entity_in_prev_d_not_a = 0

    failed_top5_turns = 0
    failed_top5_has_anchor_in_prev_d_not_a = 0
    failed_top5_has_entity_in_prev_d_not_a = 0

    # Per-domain breakdown
    by_domain_stats: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {
            "multi_turn_qrels": 0,
            "strict_passage_shift": 0,
            "strict_passage_stale_top3": 0,
            "strict_doc_shift": 0,
            "strict_doc_stale_top3": 0,
            "failed_top1": 0,
            "failed_top1_anchor_gap": 0,
            "failed_top5": 0,
            "failed_top5_anchor_gap": 0,
        }
    )

    example_stagnation: List[Dict[str, Any]] = []
    example_anchor_gap: List[Dict[str, Any]] = []

    for conv_id, conv_tasks in by_conv.items():
        for idx in range(1, len(conv_tasks)):
            prev_task = conv_tasks[idx - 1]
            curr_task = conv_tasks[idx]
            prev_tid = prev_task["task_id"]
            curr_tid = curr_task["task_id"]
            dom = curr_task["domain"]

            curr_rel = {p for p, s in qrels.get(curr_tid, {}).items() if s > 0}
            if not curr_rel:
                continue
            prev_rel = {p for p, s in qrels.get(prev_tid, {}).items() if s > 0}

            curr_ret_rec = ret_map.get(curr_tid)
            prev_ret_rec = ret_map.get(prev_tid)
            if not curr_ret_rec or not prev_ret_rec:
                continue

            total_multi_turn_with_qrels += 1
            by_domain_stats[dom]["multi_turn_qrels"] += 1

            curr_passages = curr_ret_rec.get("retrieved_passages", [])
            prev_passages = prev_ret_rec.get("retrieved_passages", [])

            curr_pids = [p["passage_id"] for p in curr_passages]
            prev_pids = [p["passage_id"] for p in prev_passages]
            prev_pid_set = set(prev_pids)

            curr_dids = [p.get("doc_id", "") for p in curr_passages if p.get("doc_id")]
            prev_dids = [p.get("doc_id", "") for p in prev_passages if p.get("doc_id")]
            prev_did_set = set(prev_dids)

            curr_gold_docs = (
                {d for d, s in qrels_doc.get(curr_tid, {}).items() if s > 0}
                if qrels_doc
                else set(curr_task.get("gold_doc_ids", []))
            )
            prev_gold_docs = (
                {d for d, s in qrels_doc.get(prev_tid, {}).items() if s > 0}
                if qrels_doc
                else set(prev_task.get("gold_doc_ids", []))
            )

            mt_types = curr_task.get("metadata", {}).get("multi_turn_types", ["Unknown"])
            mt_label = ",".join(mt_types) if isinstance(mt_types, list) else str(mt_types)
            shift_by_mt_type[mt_label]["total"] += 1

            hit1 = any(pid in curr_rel for pid in curr_pids[:1])
            hit5 = any(pid in curr_rel for pid in curr_pids[:5])
            if not hit5:
                shift_by_mt_type[mt_label]["hit5_miss"] += 1

            # --- 1. Retrieval Stagnation Metrics ---
            # 1a) Passage-level: needs at least one new passage not in prev_rel
            new_gold_passages = curr_rel - prev_rel
            if new_gold_passages:
                new_info_passage_turns += 1
                stale_non_gold = prev_pid_set - curr_rel
                if any(p in stale_non_gold for p in curr_pids[:1]):
                    new_info_stale_in_top1 += 1
                if any(p in stale_non_gold for p in curr_pids[:3]):
                    new_info_stale_in_top3 += 1
                if any(p in stale_non_gold for p in curr_pids[:5]):
                    new_info_stale_in_top5 += 1

            # 1b) Strict passage shift: curr_rel is completely disjoint from prev_rel (and prev_rel non-empty)
            if prev_rel and curr_rel.isdisjoint(prev_rel):
                strict_passage_shift_turns += 1
                by_domain_stats[dom]["strict_passage_shift"] += 1
                shift_by_mt_type[mt_label]["strict_passage_shift"] += 1
                stale_non_gold = prev_pid_set - curr_rel
                in_top1 = any(p in stale_non_gold for p in curr_pids[:1])
                in_top3 = any(p in stale_non_gold for p in curr_pids[:3])
                in_top5 = any(p in stale_non_gold for p in curr_pids[:5])
                if in_top1:
                    strict_passage_stale_in_top1 += 1
                    if not hit1:
                        strict_passage_stale_caused_top1_miss += 1
                if in_top3:
                    strict_passage_stale_in_top3 += 1
                    by_domain_stats[dom]["strict_passage_stale_top3"] += 1
                    shift_by_mt_type[mt_label]["stale_in_top3"] += 1
                    if len(example_stagnation) < 10 and not hit1:
                        example_stagnation.append(
                            {
                                "task_id": curr_tid,
                                "domain": dom,
                                "multi_turn_types": mt_types,
                                "prev_query": prev_task.get("current_query", ""),
                                "curr_query": curr_task.get("current_query", ""),
                                "rewritten_query": query_map.get(curr_tid, {}).get("query", ""),
                                "stale_overlap_top3": [p for p in curr_pids[:3] if p in stale_non_gold],
                            }
                        )
                if in_top5:
                    strict_passage_stale_in_top5 += 1

            # 1c) Strict document shift: curr_gold_docs disjoint from prev_gold_docs
            if prev_gold_docs and curr_gold_docs and curr_gold_docs.isdisjoint(prev_gold_docs):
                strict_doc_shift_turns += 1
                by_domain_stats[dom]["strict_doc_shift"] += 1
                stale_docs = prev_did_set - curr_gold_docs
                if any(d in stale_docs for d in curr_dids[:1]):
                    strict_doc_stale_in_top1 += 1
                if any(d in stale_docs for d in curr_dids[:3]):
                    strict_doc_stale_in_top3 += 1
                    by_domain_stats[dom]["strict_doc_stale_top3"] += 1
                if any(d in stale_docs for d in curr_dids[:5]):
                    strict_doc_stale_in_top5 += 1
                if any(d in prev_gold_docs for d in curr_dids[:3]):
                    strict_doc_prev_gold_in_top3 += 1

            # --- 2. Cross-Turn Corpus-Anchor Gap Metrics ---
            if gold_texts:
                # Extract previous assistant answer a_{t-1} from curr_task history
                history = curr_task.get("history", [])
                prev_assistant_texts = [
                    h.get("text", "") for h in history if h.get("role") == "assistant"
                ]
                prev_user_texts = [
                    h.get("text", "") for h in history if h.get("role") == "user"
                ]
                hist_text = "\n".join(prev_user_texts + prev_assistant_texts)
                rewritten_q = query_map.get(curr_tid, {}).get("query", curr_task.get("current_query", ""))
                known_text = f"{hist_text}\n{curr_task.get('current_query', '')}\n{rewritten_q}"

                prev_d_text = "\n".join(
                    f"{p.get('title', '')}\n{p.get('text', '')}" for p in prev_passages[:5]
                )
                gold_text = "\n".join(gold_texts.get(pid, "") for pid in curr_rel if pid in gold_texts)

                if gold_text and prev_d_text:
                    gold_terms = extract_salient_terms(gold_text)
                    known_terms = extract_salient_terms(known_text)
                    prev_d_terms = extract_salient_terms(prev_d_text)
                    missing_but_in_prev_d = (gold_terms - known_terms) & prev_d_terms

                    gold_ents = extract_entity_phrases(gold_text)
                    known_ents = extract_entity_phrases(known_text)
                    prev_d_ents = extract_entity_phrases(prev_d_text)
                    missing_ents_in_prev_d = (gold_ents - known_ents) & prev_d_ents

                    if not hit1:
                        failed_top1_turns += 1
                        by_domain_stats[dom]["failed_top1"] += 1
                        if len(missing_but_in_prev_d) >= 2:
                            failed_top1_has_anchor_in_prev_d_not_a += 1
                            by_domain_stats[dom]["failed_top1_anchor_gap"] += 1
                        if len(missing_ents_in_prev_d) >= 1:
                            failed_top1_has_entity_in_prev_d_not_a += 1

                    if not hit5:
                        failed_top5_turns += 1
                        by_domain_stats[dom]["failed_top5"] += 1
                        if len(missing_but_in_prev_d) >= 2:
                            failed_top5_has_anchor_in_prev_d_not_a += 1
                            by_domain_stats[dom]["failed_top5_anchor_gap"] += 1
                            if len(example_anchor_gap) < 10:
                                example_anchor_gap.append(
                                    {
                                        "task_id": curr_tid,
                                        "domain": dom,
                                        "curr_query": curr_task.get("current_query", ""),
                                        "rewritten_query": rewritten_q,
                                        "missing_terms_in_prev_D": sorted(missing_but_in_prev_d)[:10],
                                        "missing_entities_in_prev_D": sorted(missing_ents_in_prev_d)[:6],
                                    }
                                )
                        if len(missing_ents_in_prev_d) >= 1:
                            failed_top5_has_entity_in_prev_d_not_a += 1

    def rate(num: int, den: int) -> float:
        return round(num / den, 4) if den > 0 else 0.0

    by_domain_summary = {}
    for dom, st in sorted(by_domain_stats.items()):
        by_domain_summary[dom] = {
            **st,
            "strict_passage_stale_top3_rate": rate(st["strict_passage_stale_top3"], st["strict_passage_shift"]),
            "strict_doc_stale_top3_rate": rate(st["strict_doc_stale_top3"], st["strict_doc_shift"]),
            "failed_top1_anchor_gap_rate": rate(st["failed_top1_anchor_gap"], st["failed_top1"]),
            "failed_top5_anchor_gap_rate": rate(st["failed_top5_anchor_gap"], st["failed_top5"]),
        }

    return {
        "total_multi_turn_with_qrels": total_multi_turn_with_qrels,
        "stagnation": {
            "strict_passage_shift_turns": strict_passage_shift_turns,
            "strict_passage_stale_in_top1_rate": rate(strict_passage_stale_in_top1, strict_passage_shift_turns),
            "strict_passage_stale_in_top3_rate": rate(strict_passage_stale_in_top3, strict_passage_shift_turns),
            "strict_passage_stale_in_top5_rate": rate(strict_passage_stale_in_top5, strict_passage_shift_turns),
            "strict_passage_stale_top1_miss_rate": rate(strict_passage_stale_caused_top1_miss, strict_passage_shift_turns),
            "new_info_passage_turns": new_info_passage_turns,
            "new_info_stale_in_top1_rate": rate(new_info_stale_in_top1, new_info_passage_turns),
            "new_info_stale_in_top3_rate": rate(new_info_stale_in_top3, new_info_passage_turns),
            "new_info_stale_in_top5_rate": rate(new_info_stale_in_top5, new_info_passage_turns),
            "strict_doc_shift_turns": strict_doc_shift_turns,
            "strict_doc_stale_in_top1_rate": rate(strict_doc_stale_in_top1, strict_doc_shift_turns),
            "strict_doc_stale_in_top3_rate": rate(strict_doc_stale_in_top3, strict_doc_shift_turns),
            "strict_doc_stale_in_top5_rate": rate(strict_doc_stale_in_top5, strict_doc_shift_turns),
            "strict_doc_prev_gold_in_top3_rate": rate(strict_doc_prev_gold_in_top3, strict_doc_shift_turns),
        },
        "corpus_anchor_gap": {
            "failed_top1_turns": failed_top1_turns,
            "failed_top1_anchor_gap_rate_ge2_terms": rate(failed_top1_has_anchor_in_prev_d_not_a, failed_top1_turns),
            "failed_top1_entity_gap_rate_ge1_entity": rate(failed_top1_has_entity_in_prev_d_not_a, failed_top1_turns),
            "failed_top5_turns": failed_top5_turns,
            "failed_top5_anchor_gap_rate_ge2_terms": rate(failed_top5_has_anchor_in_prev_d_not_a, failed_top5_turns),
            "failed_top5_entity_gap_rate_ge1_entity": rate(failed_top5_has_entity_in_prev_d_not_a, failed_top5_turns),
        },
        "by_domain": by_domain_summary,
        "by_multi_turn_type": dict(shift_by_mt_type),
        "examples_stagnation": example_stagnation,
        "examples_anchor_gap": example_anchor_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ED-CQR Pilot Study diagnostics on MT-RAG.")
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--qrels-doc", default=None)
    parser.add_argument("--retrieved", required=True)
    parser.add_argument("--queries", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    conversations = read_jsonl(args.conversations)
    qrels = read_json(args.qrels)
    qrels_doc = read_json(args.qrels_doc) if args.qrels_doc else None
    retrieved = read_jsonl(args.retrieved)
    queries = read_jsonl(args.queries) if args.queries else None
    data_root = Path(args.data_root) if args.data_root else None

    report = run_pilot_study(
        conversations=conversations,
        qrels=qrels,
        qrels_doc=qrels_doc,
        retrieved_records=retrieved,
        query_records=queries,
        data_root=data_root,
    )
    write_json(args.output, report)

    stag = report["stagnation"]
    gap = report["corpus_anchor_gap"]
    print(f"=== ED-CQR Pilot Study ({args.retrieved}) ===")
    print(f"Multi-turn tasks with qrels: {report['total_multi_turn_with_qrels']}")
    print(
        f"[Stagnation - Strict Passage Shift ({stag['strict_passage_shift_turns']} turns)] "
        f"Stale in Top-1: {stag['strict_passage_stale_in_top1_rate']:.2%}, "
        f"Top-3: {stag['strict_passage_stale_in_top3_rate']:.2%}, "
        f"Top-5: {stag['strict_passage_stale_in_top5_rate']:.2%}"
    )
    print(
        f"[Stagnation - Strict Doc Shift ({stag['strict_doc_shift_turns']} turns)] "
        f"Stale Doc in Top-1: {stag['strict_doc_stale_in_top1_rate']:.2%}, "
        f"Top-3: {stag['strict_doc_stale_in_top3_rate']:.2%}, "
        f"Top-5: {stag['strict_doc_stale_in_top5_rate']:.2%}"
    )
    print(
        f"[Corpus-Anchor Gap - Failed Top-1 ({gap['failed_top1_turns']} turns)] "
        f">=2 Missing Terms in Prev D: {gap['failed_top1_anchor_gap_rate_ge2_terms']:.2%}, "
        f">=1 Missing Entity in Prev D: {gap['failed_top1_entity_gap_rate_ge1_entity']:.2%}"
    )
    print(
        f"[Corpus-Anchor Gap - Failed Top-5 ({gap['failed_top5_turns']} turns)] "
        f">=2 Missing Terms in Prev D: {gap['failed_top5_anchor_gap_rate_ge2_terms']:.2%}, "
        f">=1 Missing Entity in Prev D: {gap['failed_top5_entity_gap_rate_ge1_entity']:.2%}"
    )
    print(f"Saved detailed report to {args.output}")


if __name__ == "__main__":
    main()
