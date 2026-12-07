"""Aggregate multiple `eval_*.json` reports into a clean Markdown + CSV comparison table.

Ideal for Captain's Step 6 final ablation table (`Baseline -> +Dir1 -> +Dir2 -> +Dir1+2`)
and for Member B / Member C experiment comparisons.

Usage:
    python -m src.evaluator.compare_runs \
        --reports results/smoke/eval_*.json \
        --out-md results/smoke/comparison.md \
        --out-csv results/smoke/comparison.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List

from src.io_utils import ensure_parent, read_json

COLUMNS = [
    ("run_name", "Run"),
    ("num_tasks", "N"),
    ("recall@1", "R@1"),
    ("recall@5", "R@5"),
    ("mrr@5", "MRR@5"),
    ("ndcg@5", "nDCG@5"),
    ("doc_recall@5", "DocR@5"),
    ("token_f1", "F1"),
    ("rouge_l", "ROUGE-L"),
    ("judge_correctness", "Correct(1-5)"),
    ("judge_faithfulness", "Faithful(1-5)"),
    ("total_latency_ms", "Lat(ms)"),
    ("prompt_tokens", "PromptTok"),
]


def _extract_row(report: Dict[str, Any]) -> Dict[str, Any]:
    ov = report.get("overall", {})
    ret = ov.get("retrieval", {})
    dret = ov.get("doc_retrieval", {})
    gen = ov.get("generation", {})
    eff = ov.get("efficiency", {})

    return {
        "run_name": report.get("run_name", "unknown"),
        "num_tasks": ov.get("num_tasks", 0),
        "recall@1": ret.get("recall@1"),
        "recall@5": ret.get("recall@5"),
        "mrr@5": ret.get("mrr@5"),
        "ndcg@5": ret.get("ndcg@5"),
        "doc_recall@5": dret.get("doc_recall@5"),
        "token_f1": gen.get("token_f1"),
        "rouge_l": gen.get("rouge_l"),
        "judge_correctness": gen.get("judge_correctness"),
        "judge_faithfulness": gen.get("judge_faithfulness"),
        "total_latency_ms": eff.get("total_latency_ms", {}).get("mean"),
        "prompt_tokens": eff.get("prompt_tokens", {}).get("mean"),
    }


def _fmt(val: Any, key: str) -> str:
    if val is None:
        return "-"
    if isinstance(val, int) or key == "num_tasks":
        return str(val)
    if isinstance(val, float):
        if key in ("total_latency_ms", "prompt_tokens"):
            return f"{val:.1f}"
        if key.startswith("judge_"):
            return f"{val:.2f}"
        return f"{val:.4f}"
    return str(val)


def format_markdown(rows: List[Dict[str, Any]]) -> str:
    headers = [label for _, label in COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        vals = [_fmt(row.get(k), k) for k, _ in COLUMNS]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare multiple MTRAG evaluation reports.")
    parser.add_argument("--reports", nargs="+", required=True, help="List of eval_*.json files.")
    parser.add_argument("--out-md", default=None, help="Optional Markdown table output path.")
    parser.add_argument("--out-csv", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    rows = [_extract_row(read_json(p)) for p in args.reports]
    md = format_markdown(rows)
    print("\n" + md)

    if args.out_md:
        p = ensure_parent(args.out_md)
        p.write_text(md, encoding="utf-8")
        print(f"[compare_runs] Saved Markdown table to {p}")

    if args.out_csv:
        p = ensure_parent(args.out_csv)
        with p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[k for k, _ in COLUMNS])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        print(f"[compare_runs] Saved CSV table to {p}")


if __name__ == "__main__":
    main()
