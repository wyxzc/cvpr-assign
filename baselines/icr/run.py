"""CLI runner for standalone ICR (Iterative Clarification and Rewriting) baseline on MT-RAG.

Runs the alternating [Clarification] -> [Rewrite] loop with local vLLM (training-free,
matching the user's ED-CQR environment), fuses trajectory retrieval results via PRRF
(Equation 7 of Cao et al., EMNLP 2025), and outputs both Dense-only Top-5 and optionally
Dense (PRRF Top-30) + Cross-Encoder Reranker (Top-5).

Usage:
    python -m baselines.icr.run \
        --conversations data/processed/all/conversations.jsonl \
        --data-root data/processed \
        --index-dir indexes/bge_large_en_v15 \
        --provider vllm --base-url http://127.0.0.1:8000/v1 --model qwen3-8b \
        --reranker-model /mnt/conda/yuxin/model/bge-reranker-v2-m3 \
        --max-iters 3 --prrf-k 60 \
        --queries-output baselines/icr/results/queries_icr.jsonl \
        --dense-output baselines/icr/results/retrieved_icr_dense_top5.jsonl \
        --rerank-output baselines/icr/results/retrieved_icr_bge_rerank_top5.jsonl \
        --stats-output baselines/icr/results/stats_icr.json \
        --workers 6 --resume
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import threading
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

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
from baselines.icr.method import ICRConfig, retrieve_icr_for_task, run_icr_trajectory
from src.io_utils import append_jsonl, read_jsonl, write_json
from src.llm_client import OpenAICompatClient
from src.schemas import QueryRecord, RetrievedRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ICR baseline on MT-RAG.")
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

    # LLM & ICR settings
    parser.add_argument("--provider", default="vllm")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-iters", type=int, default=3, help="Max clarification-rewriting rounds.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--clarify-max-tokens", type=int, default=96)
    parser.add_argument("--rewrite-max-tokens", type=int, default=128)
    parser.add_argument("--max-history-messages", type=int, default=6)
    parser.add_argument("--no-demonstrations", action="store_true")
    parser.add_argument("--no-skip-turn1", action="store_true", help="Run ICR even on Turn 1.")

    # PRRF & retrieval
    parser.add_argument("--fusion", default="prrf", choices=["prrf", "final_only"])
    parser.add_argument("--prrf-k", type=int, default=60, help="PRRF smoothing constant k (paper default: 60).")
    parser.add_argument("--pool-k", type=int, default=100, help="Per-iteration dense pool size for PRRF.")
    parser.add_argument("--coarse-k", type=int, default=30, help="Top candidates passed to Cross-Encoder reranker.")
    parser.add_argument("--top-k", type=int, default=5)

    # Replay / Outputs
    parser.add_argument(
        "--reuse-queries",
        default=None,
        help="Optional existing queries_icr.jsonl to replay trajectories without re-calling LLM.",
    )
    parser.add_argument("--queries-output", required=True)
    parser.add_argument("--dense-output", required=True)
    parser.add_argument("--rerank-output", default=None)
    parser.add_argument("--stats-output", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.corpus_path and not args.data_root:
        parser.error("Provide either --corpus-path or --data-root.")

    tasks = read_jsonl(args.conversations)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    valid_ids = {t["task_id"] for t in tasks}

    config = ICRConfig(
        max_iters=args.max_iters,
        temperature=args.temperature,
        clarify_max_tokens=args.clarify_max_tokens,
        rewrite_max_tokens=args.rewrite_max_tokens,
        max_history_messages=args.max_history_messages,
        disable_thinking=not args.enable_thinking,
        use_demonstrations=not args.no_demonstrations,
        skip_turn1=not args.no_skip_turn1,
        prrf_k=args.prrf_k,
        pool_k=args.pool_k,
        coarse_k=args.coarse_k,
        top_k=args.top_k,
        fusion=args.fusion,
    )

    q_out = Path(args.queries_output)
    q_out.parent.mkdir(parents=True, exist_ok=True)
    dense_out = Path(args.dense_output)
    dense_out.parent.mkdir(parents=True, exist_ok=True)
    rerank_out = Path(args.rerank_output) if args.rerank_output else None
    if rerank_out is not None:
        rerank_out.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- Stage 1: Iterative Clarification & Rewriting ----------------
    q_map: Dict[str, Dict[str, Any]] = {}
    if args.reuse_queries:
        q_map.update(load_completed_records(Path(args.reuse_queries), valid_ids))
        print(f"[icr] Reusing {len(q_map)}/{len(tasks)} cached ICR trajectories from {args.reuse_queries}.")
    elif args.resume:
        q_map = load_completed_records(q_out, valid_ids)
        if q_map:
            print(f"[icr] Resuming trajectory generation: {len(q_map)}/{len(tasks)} tasks done.")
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
            traj = run_icr_trajectory(client=client, task=task, config=config)
            rec = QueryRecord(
                task_id=task["task_id"],
                domain=task.get("domain", ""),
                query=traj.final_query,
                method=f"icr_{config.fusion}",
                latency_ms=traj.latency_ms,
                prompt_tokens=traj.prompt_tokens,
                completion_tokens=traj.completion_tokens,
                extra={
                    "raw_query": task.get("current_query", ""),
                    "model": traj.model,
                    "rewrites": traj.rewrites,
                    "steps": traj.steps,
                    "num_iters": len(traj.steps),
                    "stop_reason": traj.stop_reason,
                    "skipped_turn1": traj.skipped_turn1,
                },
            ).to_dict()
            with io_lock:
                q_map[task["task_id"]] = rec
                append_jsonl(q_out, rec)

        if args.workers <= 1:
            for t in tqdm(pending_gen, desc="ICR[gen]"):
                _gen_one(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_gen_one, t) for t in pending_gen]
                for fut in tqdm(
                    concurrent.futures.as_completed(futs),
                    total=len(futs),
                    desc="ICR[gen]",
                ):
                    fut.result()

    # ---------------- Stage 2: PRRF Dense Retrieval (+ Optional Rerank) ----------------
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

    dense_label = f"icr_{config.fusion}_bge_top{config.top_k}"
    rerank_tag = (args.reranker_model or "").rstrip("/").split("/")[-1]
    rerank_label = f"{dense_label}_rerank_{rerank_tag}"

    dense_map: Dict[str, Dict[str, Any]] = {}
    rerank_map: Dict[str, Dict[str, Any]] = {}

    def _run_domain(dom_tasks: List[Dict[str, Any]], retriever: Any, desc: str) -> None:
        for task in tqdm(dom_tasks, desc=desc):
            tid = task["task_id"]
            dom = task.get("domain", "")
            qrec = q_map[tid]
            rewrites = qrec.get("extra", {}).get("rewrites") or [qrec.get("query", task["current_query"])]
            q_lat = float(qrec.get("latency_ms", 0.0) or 0.0)

            final_q, dense_passages, reranked_passages, dense_ms, rr_ms = retrieve_icr_for_task(
                rewrites=rewrites,
                fallback_query=task.get("current_query", ""),
                retriever=retriever,
                reranker=reranker,
                config=config,
            )

            dense_map[tid] = RetrievedRecord(
                task_id=tid,
                domain=dom,
                query=final_q,
                retriever_name=dense_label,
                retrieved_passages=dense_passages,
                latency_ms=round(dense_ms, 3),
                query_latency_ms=round(q_lat, 2),
                extra={
                    "fusion": config.fusion,
                    "num_rewrites": len(rewrites),
                    "prrf_k": config.prrf_k,
                },
            ).to_dict()

            if rerank_out is not None and reranked_passages is not None:
                rerank_map[tid] = RetrievedRecord(
                    task_id=tid,
                    domain=dom,
                    query=final_q,
                    retriever_name=rerank_label,
                    retrieved_passages=reranked_passages,
                    latency_ms=round(dense_ms + rr_ms, 3),
                    query_latency_ms=round(q_lat, 2),
                    extra={
                        "fusion": config.fusion,
                        "num_rewrites": len(rewrites),
                        "prrf_k": config.prrf_k,
                        "dense_latency_ms": round(dense_ms, 3),
                        "rerank_latency_ms": round(rr_ms, 3),
                    },
                ).to_dict()

    if args.corpus_path:
        retriever = pool.load(index_root, Path(args.corpus_path))
        _run_domain(tasks, retriever, f"ICR[{config.fusion}]")
    else:
        data_root = Path(args.data_root)
        for dom, dom_tasks in group_tasks_by_domain(tasks):
            retriever = pool.load(index_root / dom, data_root / dom / "corpus_passages.jsonl")
            _run_domain(dom_tasks, retriever, f"ICR[{config.fusion}|{dom}]")

    ordered_q = write_ordered_jsonl(q_out, tasks, q_map)
    ordered_dense = write_ordered_jsonl(dense_out, tasks, dense_map)
    if rerank_out is not None:
        write_ordered_jsonl(rerank_out, tasks, rerank_map)

    # Diagnostics
    iter_counts: Dict[str, int] = collections.Counter()
    stop_counts: Dict[str, int] = collections.Counter()
    mt_iters: List[int] = []
    for qr in ordered_q:
        ex = qr.get("extra", {})
        n_it = int(ex.get("num_iters", 0))
        iter_counts[str(n_it)] += 1
        stop_counts[str(ex.get("stop_reason", "unknown"))] += 1
        if not ex.get("skipped_turn1"):
            mt_iters.append(n_it)

    mean_q_lat = sum(r["latency_ms"] for r in ordered_q) / max(1, len(ordered_q))
    mean_d_lat = sum(r["latency_ms"] for r in ordered_dense) / max(1, len(ordered_dense))
    mean_rr_lat = (
        sum(rerank_map[t["task_id"]]["latency_ms"] for t in tasks) / max(1, len(tasks))
        if rerank_map
        else 0.0
    )
    stats = {
        "method": f"icr_{config.fusion}",
        "num_tasks": len(ordered_q),
        "num_multi_turn": len(mt_iters),
        "mean_iters_multi_turn": round(sum(mt_iters) / max(1, len(mt_iters)), 3),
        "iter_distribution": dict(sorted(iter_counts.items())),
        "stop_reason_counts": dict(stop_counts),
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
            "max_iters": config.max_iters,
            "temperature": config.temperature,
            "fusion": config.fusion,
            "prrf_k": config.prrf_k,
            "pool_k": config.pool_k,
            "coarse_k": config.coarse_k,
            "top_k": config.top_k,
            "max_history_messages": config.max_history_messages,
            "skip_turn1": config.skip_turn1,
        },
    }
    if args.stats_output:
        write_json(args.stats_output, stats)

    print(
        f"[icr] Finished {len(ordered_q)} tasks -> {q_out}\n"
        f"  Multi-turn mean iters: {stats['mean_iters_multi_turn']:.2f}, "
        f"iter dist: {stats['iter_distribution']}, stops: {stats['stop_reason_counts']}\n"
        f"  Mean latency: gen={mean_q_lat:.1f}ms, dense={mean_d_lat:.1f}ms, "
        f"dense+rerank={mean_rr_lat:.1f}ms"
    )


if __name__ == "__main__":
    main()
