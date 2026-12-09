"""CLI runner for standalone CHIQ-AD (Mo et al., EMNLP 2024) baseline on MT-RAG.

Runs the two-step Contextual History Enhancement -> Ad-hoc Query Rewriting pipeline
using local vLLM (training-free, matching ED-CQR), and outputs both Dense-only Top-5
and optional Dense (Top-30) + Cross-Encoder Reranker (Top-5).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import threading
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

from baselines.chiq.method import CHIQConfig, retrieve_chiq_for_task, run_chiq_ad
from baselines.common.runner_utils import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_INDEX_DIR,
    DEFAULT_RERANK_MODEL,
    DomainRetrieverPool,
    group_tasks_by_domain,
    load_completed_records,
    load_reranker,
    write_ordered_jsonl,
)
from src.io_utils import append_jsonl, read_jsonl, write_json
from src.llm_client import OpenAICompatClient
from src.schemas import QueryRecord, RetrievedRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CHIQ-AD baseline on MT-RAG.")
    # Data & index
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--corpus-path", default=None)
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model-name", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=128)

    # Reranker
    parser.add_argument("--reranker-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--rerank-batch-size", type=int, default=32)

    # LLM & CHIQ settings
    parser.add_argument("--provider", default="vllm")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enhance-max-tokens", type=int, default=220)
    parser.add_argument("--rewrite-max-tokens", type=int, default=128)
    parser.add_argument("--max-history-messages", type=int, default=6)
    parser.add_argument("--no-demonstrations", action="store_true")
    parser.add_argument("--no-skip-turn1", action="store_true")
    parser.add_argument("--coarse-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)

    # Replay / Outputs
    parser.add_argument("--reuse-queries", default=None)
    parser.add_argument("--queries-output", required=True)
    parser.add_argument("--dense-output", required=True)
    parser.add_argument("--rerank-output", default=None)
    parser.add_argument("--stats-output", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.corpus_path and not args.data_root:
        parser.error("Provide either --corpus-path or --data-root.")

    tasks = read_jsonl(args.conversations)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    valid_ids = {t["task_id"] for t in tasks}

    config = CHIQConfig(
        temperature=args.temperature,
        enhance_max_tokens=args.enhance_max_tokens,
        rewrite_max_tokens=args.rewrite_max_tokens,
        max_history_messages=args.max_history_messages,
        disable_thinking=not args.enable_thinking,
        use_demonstrations=not args.no_demonstrations,
        skip_turn1=not args.no_skip_turn1,
        coarse_k=args.coarse_k,
        top_k=args.top_k,
    )

    q_out = Path(args.queries_output)
    q_out.parent.mkdir(parents=True, exist_ok=True)
    dense_out = Path(args.dense_output)
    dense_out.parent.mkdir(parents=True, exist_ok=True)
    rerank_out = Path(args.rerank_output) if args.rerank_output else None
    if rerank_out is not None:
        rerank_out.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- Stage 1: CHIQ-AD Two-Step Generation ----------------
    q_map: Dict[str, Dict[str, Any]] = {}
    if args.reuse_queries:
        q_map.update(load_completed_records(Path(args.reuse_queries), valid_ids))
        print(f"[chiq] Reusing {len(q_map)}/{len(tasks)} cached CHIQ-AD queries from {args.reuse_queries}.")
    elif args.resume:
        q_map = load_completed_records(q_out, valid_ids)
        if q_map:
            print(f"[chiq] Resuming generation: {len(q_map)}/{len(tasks)} tasks done.")
    else:
        if q_out.exists():
            q_out.unlink()

    pending_gen = [t for t in tasks if t["task_id"] not in q_map]
    if pending_gen:
        client = OpenAICompatClient(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
        io_lock = threading.Lock()

        def _gen_one(task: Dict[str, Any]) -> None:
            res = run_chiq_ad(client=client, task=task, config=config)
            rec = QueryRecord(
                task_id=task["task_id"],
                domain=task.get("domain", ""),
                query=res.query,
                method="chiq_ad",
                latency_ms=res.latency_ms,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                extra={
                    "raw_query": task.get("current_query", ""),
                    "model": res.model,
                    "skipped_turn1": res.skipped_turn1,
                    "enhancement": res.enhancement.to_dict(),
                },
            ).to_dict()
            with io_lock:
                q_map[task["task_id"]] = rec
                append_jsonl(q_out, rec)

        if args.workers <= 1:
            for t in tqdm(pending_gen, desc="CHIQ-AD[gen]"):
                _gen_one(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_gen_one, t) for t in pending_gen]
                for fut in tqdm(
                    concurrent.futures.as_completed(futs),
                    total=len(futs),
                    desc="CHIQ-AD[gen]",
                ):
                    fut.result()

    # ---------------- Stage 2: Dense Retrieval (+ Optional Rerank) ----------------
    reranker = load_reranker(
        args.reranker_model if rerank_out is not None else None,
        device=args.reranker_device or args.device,
        batch_size=args.rerank_batch_size,
    )
    pool = DomainRetrieverPool(
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
    )
    index_root = Path(args.index_dir)

    dense_label = f"chiq_ad_bge_top{config.top_k}"
    rerank_tag = (args.reranker_model or "").rstrip("/").split("/")[-1]
    rerank_label = f"{dense_label}_rerank_{rerank_tag}"

    dense_map: Dict[str, Dict[str, Any]] = {}
    rerank_map: Dict[str, Dict[str, Any]] = {}

    def _run_domain(dom_tasks: List[Dict[str, Any]], retriever: Any, desc: str) -> None:
        for task in tqdm(dom_tasks, desc=desc):
            tid = task["task_id"]
            dom = task.get("domain", "")
            qrec = q_map[tid]
            query = qrec.get("query") or task["current_query"]
            q_lat = float(qrec.get("latency_ms", 0.0) or 0.0)

            dense_passages, reranked_passages, dense_ms, rr_ms = retrieve_chiq_for_task(
                query=query,
                retriever=retriever,
                reranker=reranker,
                config=config,
            )

            dense_map[tid] = RetrievedRecord(
                task_id=tid,
                domain=dom,
                query=query,
                retriever_name=dense_label,
                retrieved_passages=dense_passages,
                latency_ms=round(dense_ms, 3),
                query_latency_ms=round(q_lat, 2),
                extra={"method": "chiq_ad"},
            ).to_dict()

            if rerank_out is not None and reranked_passages is not None:
                rerank_map[tid] = RetrievedRecord(
                    task_id=tid,
                    domain=dom,
                    query=query,
                    retriever_name=rerank_label,
                    retrieved_passages=reranked_passages,
                    latency_ms=round(dense_ms + rr_ms, 3),
                    query_latency_ms=round(q_lat, 2),
                    extra={
                        "method": "chiq_ad",
                        "dense_latency_ms": round(dense_ms, 3),
                        "rerank_latency_ms": round(rr_ms, 3),
                    },
                ).to_dict()

    if args.corpus_path:
        retriever = pool.load(index_root, Path(args.corpus_path))
        _run_domain(tasks, retriever, "CHIQ-AD")
    else:
        data_root = Path(args.data_root)
        for dom, dom_tasks in group_tasks_by_domain(tasks):
            retriever = pool.load(index_root / dom, data_root / dom / "corpus_passages.jsonl")
            _run_domain(dom_tasks, retriever, f"CHIQ-AD[{dom}]")

    ordered_q = write_ordered_jsonl(q_out, tasks, q_map)
    ordered_dense = write_ordered_jsonl(dense_out, tasks, dense_map)
    if rerank_out is not None:
        write_ordered_jsonl(rerank_out, tasks, rerank_map)

    # Diagnostics
    mt_total = 0
    parse_ok = 0
    topic_switches = 0
    for qr in ordered_q:
        ex = qr.get("extra", {})
        if not ex.get("skipped_turn1"):
            mt_total += 1
            enh = ex.get("enhancement", {})
            if enh.get("parse_ok"):
                parse_ok += 1
            if enh.get("topic_switch"):
                topic_switches += 1

    mean_q_lat = sum(r["latency_ms"] for r in ordered_q) / max(1, len(ordered_q))
    mean_d_lat = sum(r["latency_ms"] for r in ordered_dense) / max(1, len(ordered_dense))
    mean_rr_lat = (
        sum(rerank_map[t["task_id"]]["latency_ms"] for t in tasks) / max(1, len(tasks))
        if rerank_map
        else 0.0
    )
    stats = {
        "method": "chiq_ad",
        "num_tasks": len(ordered_q),
        "num_multi_turn": mt_total,
        "enhance_json_parse_ok_rate": round(parse_ok / max(1, mt_total), 4),
        "topic_switch_rate": round(topic_switches / max(1, mt_total), 4),
        "topic_switch_count": topic_switches,
        "mean_query_latency_ms": round(mean_q_lat, 2),
        "mean_dense_latency_ms": round(mean_d_lat, 2),
        "mean_dense_plus_rerank_latency_ms": round(mean_rr_lat, 2),
        "mean_prompt_tokens": round(
            sum(r.get("prompt_tokens", 0) for r in ordered_q) / max(1, len(ordered_q)), 1
        ),
        "mean_completion_tokens": round(
            sum(r.get("completion_tokens", 0) for r in ordered_q) / max(1, len(ordered_q)), 1
        ),
        "config": {
            "temperature": config.temperature,
            "max_history_messages": config.max_history_messages,
            "skip_turn1": config.skip_turn1,
            "coarse_k": config.coarse_k,
            "top_k": config.top_k,
        },
    }
    if args.stats_output:
        write_json(args.stats_output, stats)

    print(
        f"[chiq] Finished {len(ordered_q)} tasks -> {q_out}\n"
        f"  Enhancement JSON parse OK: {stats['enhance_json_parse_ok_rate']:.2%}, "
        f"Topic switches: {topic_switches}/{mt_total} ({stats['topic_switch_rate']:.2%})\n"
        f"  Mean latency: gen={mean_q_lat:.1f}ms, dense={mean_d_lat:.1f}ms, "
        f"dense+rerank={mean_rr_lat:.1f}ms"
    )


if __name__ == "__main__":
    main()
