"""End-to-end pipeline orchestrator driven by YAML config (supports plugging in teammate JSONL files).

Usage:
    # Run smoke test with DeepSeek API
    python -m src.run_pipeline --config configs/smoke_deepseek.yaml

    # Plug in Member B's queries_*.jsonl and evaluate through Captain's retriever + generator + evaluator
    python -m src.run_pipeline --config configs/full_qwen3_8b_bge_large.yaml \
        --run-name ablation_dir1_memberB \
        --queries-override results/member_b/queries_ours.jsonl

    # Plug in Member C's retrieved_*.jsonl and evaluate through Captain's generator + evaluator
    python -m src.run_pipeline --config configs/full_qwen3_8b_bge_large.yaml \
        --run-name ablation_dir2_memberC \
        --retrieved-override results/member_c/retrieved_hybrid_rerank.jsonl
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _run_module(module: str, cli_args: List[str]) -> None:
    cmd = [sys.executable, "-m", module] + cli_args
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end MTRAG pipeline from a YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML configuration file.")
    parser.add_argument("--run-name", default=None, help="Override run_name in config.")
    parser.add_argument(
        "--queries-override",
        default=None,
        help="Skip query building and use an existing queries_*.jsonl (e.g., from Member B).",
    )
    parser.add_argument(
        "--retrieved-override",
        default=None,
        help="Skip query building + retrieval and use an existing retrieved_*.jsonl (e.g., from Member C).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Stop after retrieval and run retrieval-only evaluation (zero LLM cost).",
    )
    parser.add_argument("--skip-judge", action="store_true", help="Disable LLM-as-a-Judge.")
    parser.add_argument("--limit", type=int, default=0, help="Override task limit for quick tests.")
    args = parser.parse_args()

    cfg: Dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_name = args.run_name or cfg["run_name"]
    out_dir = Path(cfg.get("output_dir", f"results/runs/{run_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    qb_cfg = cfg.get("query_builder", {})
    ret_cfg = cfg.get("retriever", {})
    gen_cfg = cfg.get("generator", {})
    eval_cfg = cfg.get("evaluator", {})

    limit = args.limit if args.limit > 0 else int(cfg.get("limit", 0) or 0)
    conversations = data_cfg["conversations"]

    queries_path = args.queries_override or str(out_dir / f"queries_{run_name}.jsonl")
    retrieved_path = args.retrieved_override or str(out_dir / f"retrieved_{run_name}.jsonl")
    answers_path = str(out_dir / f"answers_{run_name}.jsonl")
    eval_path = str(out_dir / f"eval_{run_name}.json")
    details_path = str(out_dir / f"eval_details_{run_name}.jsonl")

    # Stage 1: Query Construction
    if not args.retrieved_override and not args.queries_override:
        qb_args = [
            "--conversations", conversations,
            "--method", qb_cfg.get("method", "current_turn"),
            "--output", queries_path,
        ]
        if qb_cfg.get("provider"):
            qb_args += ["--provider", qb_cfg["provider"]]
        if qb_cfg.get("model"):
            qb_args += ["--model", qb_cfg["model"]]
        if qb_cfg.get("base_url"):
            qb_args += ["--base-url", qb_cfg["base_url"]]
        if limit > 0:
            qb_args += ["--limit", str(limit)]
        if qb_cfg.get("resume"):
            qb_args.append("--resume")
        _run_module("src.query_builder.run_build_queries", qb_args)

    # Validate queries contract
    if not args.retrieved_override:
        _run_module("src.schemas", ["--type", "queries", "--path", queries_path])

    # Stage 2: Retrieval
    if not args.retrieved_override:
        ret_args = [
            "--retriever", ret_cfg.get("type", "bm25"),
            "--index-dir", ret_cfg["index_dir"],
            "--queries", queries_path,
            "--top-k", str(ret_cfg.get("top_k", 5)),
            "--output", retrieved_path,
        ]
        if data_cfg.get("corpus_path"):
            ret_args += ["--corpus-path", data_cfg["corpus_path"]]
        elif data_cfg.get("data_root"):
            ret_args += ["--data-root", data_cfg["data_root"]]
        if ret_cfg.get("model_name"):
            ret_args += ["--model-name", ret_cfg["model_name"]]
        if ret_cfg.get("device"):
            ret_args += ["--device", ret_cfg["device"]]
        if ret_cfg.get("batch_size"):
            ret_args += ["--batch-size", str(ret_cfg["batch_size"])]
        if ret_cfg.get("rebuild_index"):
            ret_args.append("--rebuild-index")
        _run_module("src.retriever.run_retrieve", ret_args)

    _run_module("src.schemas", ["--type", "retrieved", "--path", retrieved_path])

    # Stage 3: Generation
    if not args.retrieval_only:
        gen_args = [
            "--conversations", conversations,
            "--retrieved", retrieved_path,
            "--output", answers_path,
            "--provider", gen_cfg.get("provider", "deepseek"),
            "--temperature", str(gen_cfg.get("temperature", 0.0)),
            "--max-tokens", str(gen_cfg.get("max_tokens", 512)),
            "--max-passages", str(gen_cfg.get("max_passages", 5)),
            "--max-history-messages", str(gen_cfg.get("max_history_messages", 6)),
        ]
        if gen_cfg.get("model"):
            gen_args += ["--model", gen_cfg["model"]]
        if gen_cfg.get("disable_thinking"):
            gen_args.append("--disable-thinking")
        if gen_cfg.get("base_url"):
            gen_args += ["--base-url", gen_cfg["base_url"]]
        if gen_cfg.get("max_total_context_chars"):
            gen_args += ["--max-total-context-chars", str(gen_cfg["max_total_context_chars"])]
        if limit > 0:
            gen_args += ["--limit", str(limit)]
        if gen_cfg.get("resume", True):
            gen_args.append("--resume")
        _run_module("src.generator.run_generate", gen_args)
        _run_module("src.schemas", ["--type", "answers", "--path", answers_path])

    # Stage 4: Unified Evaluation
    eval_args = [
        "--run-name", run_name,
        "--conversations", conversations,
        "--qrels", data_cfg["qrels"],
        "--retrieved", retrieved_path,
        "--output", eval_path,
        "--details-output", details_path,
    ]
    if data_cfg.get("qrels_doc"):
        eval_args += ["--qrels-doc", data_cfg["qrels_doc"]]
    if not args.retrieval_only:
        eval_args += ["--answers", answers_path]
        use_judge = bool(eval_cfg.get("use_judge", False)) and not args.skip_judge
        if use_judge:
            eval_args.append("--use-judge")
            if eval_cfg.get("judge_provider"):
                eval_args += ["--judge-provider", eval_cfg["judge_provider"]]
            if eval_cfg.get("judge_model"):
                eval_args += ["--judge-model", eval_cfg["judge_model"]]
            if eval_cfg.get("judge_base_url"):
                eval_args += ["--judge-base-url", eval_cfg["judge_base_url"]]
            if eval_cfg.get("judge_cache"):
                eval_args += ["--judge-cache", eval_cfg["judge_cache"]]
    _run_module("src.evaluator.run_eval", eval_args)
    print(f"\n[pipeline] Finished '{run_name}'! Summary: {eval_path}")


if __name__ == "__main__":
    main()
