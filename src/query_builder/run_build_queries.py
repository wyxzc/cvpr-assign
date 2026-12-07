"""CLI runner for Query Builders (produces standardized `queries_<method>.jsonl`).

Usage:
    # Baseline (current turn only, no LLM calls)
    python -m src.query_builder.run_build_queries \
        --conversations data/processed/smoke_govt/conversations.jsonl \
        --method current_turn \
        --output results/smoke/queries_current_turn.jsonl

    # LLM Rewrite via DeepSeek API (or vLLM)
    python -m src.query_builder.run_build_queries \
        --conversations data/processed/smoke_govt/conversations.jsonl \
        --method llm_rewrite --provider deepseek --model deepseek-chat \
        --output results/smoke/queries_llm_rewrite.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from tqdm import tqdm

from src.io_utils import append_jsonl, read_jsonl, write_jsonl
from src.query_builder.methods import create_query_builder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Query Builder over MTRAG conversations.")
    parser.add_argument("--conversations", required=True, help="Input conversations.jsonl path.")
    parser.add_argument(
        "--method",
        required=True,
        choices=["current_turn", "history_concat", "official_rewrite", "llm_rewrite"],
        help="Query construction method.",
    )
    parser.add_argument("--output", required=True, help="Output queries_*.jsonl path.")
    parser.add_argument("--provider", default="deepseek", help="LLM provider (for llm_rewrite).")
    parser.add_argument("--model", default=None, help="LLM model name (for llm_rewrite).")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=4,
        help="Max history turns (for history_concat).",
    )
    parser.add_argument(
        "--include-assistant",
        action="store_true",
        help="Include assistant responses in history_concat (default: user turns only).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (0 = all).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file, skipping already completed task_ids.",
    )
    args = parser.parse_args()

    tasks = read_jsonl(args.conversations)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_path = Path(args.output)
    done_ids: Dict[str, bool] = {}
    if args.resume and out_path.exists():
        existing = read_jsonl(out_path)
        deduped = []
        for rec in existing:
            tid = rec["task_id"]
            if tid not in done_ids:
                done_ids[tid] = True
                deduped.append(rec)
        if len(deduped) != len(existing):
            write_jsonl(out_path, deduped)
        print(f"[query_builder] Resuming: found {len(done_ids)} completed tasks in {out_path}.")
    elif out_path.exists():
        out_path.unlink()

    builder = create_query_builder(
        method=args.method,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        max_history_turns=args.max_history_turns,
        user_only=not args.include_assistant,
    )

    if args.resume:
        for task in tqdm(tasks, desc=f"QueryBuilder[{args.method}]"):
            if task["task_id"] in done_ids:
                continue
            rec = builder.build(task).to_dict()
            append_jsonl(out_path, rec)
    else:
        results = []
        for task in tqdm(tasks, desc=f"QueryBuilder[{args.method}]"):
            results.append(builder.build(task).to_dict())
        write_jsonl(out_path, results)

    print(f"[query_builder] Saved queries to {out_path} ({len(tasks)} tasks).")


if __name__ == "__main__":
    main()
