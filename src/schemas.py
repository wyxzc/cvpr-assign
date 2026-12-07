"""Standard data schemas and JSONL contract validators for MTRAG collaboration.

Modules exchange ONLY standardized JSONL files:
  1. `conversations.jsonl`  (Frozen dataset prepared by Captain)
  2. `queries_<method>.jsonl` (Produced by Query Builder / Member B)
  3. `retrieved_<config>.jsonl` (Produced by Retriever / Captain or Member C)
  4. `answers_<run>.jsonl` (Produced by Generator / Captain)

CLI usage:
    python -m src.schemas --type queries --path results/queries_current.jsonl
    python -m src.schemas --type retrieved --path results/retrieved_bm25.jsonl
    python -m src.schemas --type answers --path results/answers_baseline.jsonl
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.io_utils import read_jsonl


@dataclass
class HistoryTurn:
    role: str  # "user" or "assistant"
    text: str


@dataclass
class ConversationTask:
    task_id: str
    conv_id: str
    turn_id: int
    domain: str
    history: List[Dict[str, str]]
    current_query: str
    gold_answers: List[str] = field(default_factory=list)
    gold_passage_ids: List[str] = field(default_factory=list)
    gold_doc_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QueryRecord:
    task_id: str
    domain: str
    query: str
    method: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedPassage:
    passage_id: str
    score: float
    rank: int
    text: str
    title: str = ""
    doc_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedRecord:
    task_id: str
    domain: str
    query: str
    retriever_name: str
    retrieved_passages: List[Dict[str, Any]]
    latency_ms: float = 0.0
    query_latency_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnswerRecord:
    task_id: str
    domain: str
    query: str
    answer: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    query_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    context_passage_ids: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_query_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize minor teammate field aliases (e.g., rewritten_query -> query)."""
    out = dict(rec)
    if "query" not in out and "rewritten_query" in out:
        out["query"] = out["rewritten_query"]
    if "latency_ms" not in out:
        out["latency_ms"] = 0.0
    if "method" not in out:
        out["method"] = "unknown"
    return out


def validate_records(
    records: List[Dict[str, Any]],
    record_type: str,
    expected_task_ids: Optional[Set[str]] = None,
) -> Tuple[bool, List[str]]:
    """Validate a list of JSONL records against the project interface contract."""
    errors: List[str] = []
    if not records:
        return False, ["File contains 0 records."]

    seen_ids: Set[str] = set()

    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            errors.append(f"Line {idx}: record must be a JSON object.")
            continue

        task_id = rec.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            errors.append(f"Line {idx}: missing or empty string 'task_id'.")
            continue
        if task_id in seen_ids:
            errors.append(f"Line {idx}: duplicate task_id '{task_id}'.")
        seen_ids.add(task_id)

        if record_type == "conversations":
            for key in ("conv_id", "domain", "current_query"):
                if not isinstance(rec.get(key), str):
                    errors.append(f"Line {idx} ({task_id}): missing string '{key}'.")
            if not isinstance(rec.get("turn_id"), int):
                errors.append(f"Line {idx} ({task_id}): missing int 'turn_id'.")
            if not isinstance(rec.get("history"), list):
                errors.append(f"Line {idx} ({task_id}): missing list 'history'.")

        elif record_type == "queries":
            q = rec.get("query") if "query" in rec else rec.get("rewritten_query")
            if not isinstance(q, str) or not q.strip():
                errors.append(
                    f"Line {idx} ({task_id}): missing non-empty string 'query' (or 'rewritten_query')."
                )

        elif record_type == "retrieved":
            passages = rec.get("retrieved_passages")
            if not isinstance(passages, list):
                errors.append(
                    f"Line {idx} ({task_id}): missing list 'retrieved_passages'."
                )
            else:
                for p_idx, p in enumerate(passages):
                    if not isinstance(p, dict):
                        errors.append(
                            f"Line {idx} ({task_id}): retrieved_passages[{p_idx}] must be an object."
                        )
                        continue
                    if not isinstance(p.get("passage_id"), str) or not p["passage_id"]:
                        errors.append(
                            f"Line {idx} ({task_id}): retrieved_passages[{p_idx}] missing 'passage_id'."
                        )
                    if not isinstance(p.get("text"), str):
                        errors.append(
                            f"Line {idx} ({task_id}): retrieved_passages[{p_idx}] missing string 'text'."
                        )

        elif record_type == "answers":
            if not isinstance(rec.get("answer"), str):
                errors.append(f"Line {idx} ({task_id}): missing string 'answer'.")
            if not isinstance(rec.get("model"), str):
                errors.append(f"Line {idx} ({task_id}): missing string 'model'.")
        else:
            errors.append(f"Unknown record_type '{record_type}'.")
            break

        if len(errors) >= 30:
            errors.append("... truncated after 30 errors.")
            break

    if expected_task_ids is not None:
        missing = expected_task_ids - seen_ids
        extra = seen_ids - expected_task_ids
        if missing:
            sample = sorted(missing)[:5]
            errors.append(
                f"Missing {len(missing)} expected task_ids (e.g. {sample})."
            )
        if extra:
            sample = sorted(extra)[:5]
            errors.append(
                f"Found {len(extra)} unexpected task_ids not in dataset (e.g. {sample})."
            )

    return len(errors) == 0, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MTRAG JSONL contract files.")
    parser.add_argument(
        "--type",
        required=True,
        choices=["conversations", "queries", "retrieved", "answers"],
        help="Contract type to validate.",
    )
    parser.add_argument("--path", required=True, help="Path to JSONL file.")
    parser.add_argument(
        "--reference-conversations",
        default=None,
        help="Optional conversations.jsonl to check exact task_id coverage.",
    )
    args = parser.parse_args()

    records = read_jsonl(args.path)
    expected_ids: Optional[Set[str]] = None
    if args.reference_conversations:
        ref_records = read_jsonl(args.reference_conversations)
        expected_ids = {r["task_id"] for r in ref_records}

    ok, errors = validate_records(records, args.type, expected_task_ids=expected_ids)
    if ok:
        print(f"[OK] {args.path} is valid ({args.type}, {len(records)} records).")
        sys.exit(0)
    else:
        print(f"[INVALID] {args.path} failed {args.type} validation:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
