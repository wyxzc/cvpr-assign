"""CLI runner for standalone LLM4CS-RAR baseline reproduction on MT-RAG.

Generates CoT+RAR multi-sample rewrites & hypothetical responses using local vLLM
(or any OpenAI-compatible provider), aggregates intent embeddings with Mean/MaxProb/SC,
and evaluates Dense-only (Top-5) and optionally Dense (Top-30) + Cross-Encoder Reranker (Top-5).

Usage:
    python -m baselines.llm4cs_rar.run \
        --conversations data/processed/all/conversations.jsonl \
        --data-root data/processed \
        --index-dir indexes/bge_large_en_v15 \
        --provider vllm --base-url http://127.0.0.1:8000/v1 --model qwen3-8b \
        --reranker-model /mnt/conda/yuxin/model/bge-reranker-v2-m3 \
        --n-samples 5 --temperature 0.7 --aggregation mean \
        --queries-output baselines/llm4cs_rar/results/queries_llm4cs_rar.jsonl \
        --dense-output baselines/llm4cs_rar/results/retrieved_llm4cs_rar_dense_top5.jsonl \
        --rerank-output baselines/llm4cs_rar/results/retrieved_llm4cs_rar_bge_rerank_top5.jsonl \
        --stats-output baselines/llm4cs_rar/results/stats_llm4cs_rar.json \
        --workers 6 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from baselines.llm4cs_rar.method import (
    LLM4CSRARConfig,
    generate_rar_samples,
    retrieve_rar_for_task,
)
from src.io_utils import append_jsonl, read_jsonl, write_json
from src.llm_client import OpenAICompatClient
from src.schemas import QueryRecord, RetrievedRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM4CS-RAR baseline on MT-RAG.")
    # Data & index
    parser.add_argument("--conversations", required=True, help="Input conversations.jsonl path.")
    parser.add_argument("--data-root", default=None, help="Processed data root for multi-domain routing.")
    parser.add_argument("--corpus-path", default=None, help="Single corpus JSONL path (e.g. smoke_govt).")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Pre-built FAISS index directory.")
    parser.add_argument("--model-name", default=DEFAULT_EMBED_MODEL, help="Dense embedding model.")
    parser.add_argument("--device", default=None, help="Device for dense retriever.")
    parser.add_argument("--batch-size", type=int, default=128)

    # Reranker
    parser.add_argument(
        "--reranker-model",
        default=DEFAULT_RERANK_MODEL,
        help="Cross-Encoder reranker model path (pass 'none' to disable).",
    )
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--rerank-batch-size", type=int, default=32)

    # LLM settings
    parser.add_argument("--provider", default="vllm")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--n-samples", type=int, default=5, help="Number of RAR samples N (paper default: 5).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (paper default: 0.7).")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-history-messages", type=int, default=6)
    parser.add_argument("--no-demonstrations", action="store_true")
    parser.add_argument("--skip-turn1", action="store_true", help="Optionally skip RAR on turn 1.")

    # Aggregation & retrieval settings
    parser.add_argument(
        "--aggregation",
        default="mean",
        choices=["mean", "maxprob", "sc"],
        help="LLM4CS intent aggregation strategy (default: mean).",
    )
    parser.add_argument("--response-weight", type=float, default=0.5)
    parser.add_argument(
        "--response-as-query",
        action="store_true",
        help="Encode hypothetical responses with BGE query instruction (default: encode as passage).",
    )
    parser.add_argument("--coarse-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)

    # Replay / Outputs
    parser.add_argument(
        "--reuse-queries",
        default=None,
        help="Optional existing queries_llm4cs_rar.jsonl to skip LLM calls and re-run retrieval/aggregation.",
    )
    parser.add_argument("--queries-output", required=True)
    parser.add_argument("--dense-output", required=True, help="Output JSONL for Dense-only Top-K retrieval.")
    parser.add_argument("--rerank-output", default=None, help="Optional output JSONL for Dense+Reranker Top-K.")
    parser.add_argument("--stats-output", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent LLM generation workers.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.corpus_path and not args.data_root:
        parser.error("Provide either --corpus-path or --data-root.")

    tasks = read_jsonl(args.conversations)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    valid_ids = {t["task_id"] for t in tasks}

    config = LLM4CSRARConfig(
        n_samples=args.n_samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_history_messages=args.max_history_messages,
        disable_thinking=not args.enable_thinking,
        use_demonstrations=not args.no_demonstrations,
        skip_turn1=args.skip_turn1,
        aggregation=args.aggregation,
        response_weight=args.response_weight,
        response_as_query=args.response_as_query,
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

    # ---------------- Stage 1: CoT+RAR Multi-Sample Generation ----------------
    q_map: Dict[str, Dict[str, Any]] = {}
    if args.reuse_queries:
        loaded = load_completed_records(Path(args.reuse_queries), valid_ids)
        q_map.update(loaded)
        print(f"[llm4cs_rar] Reusing {len(q_map)}/{len(tasks)} cached RAR generations from {args.reuse_queries}.")
    elif args.resume:
        q_map = load_completed_records(q_out, valid_ids)
        if q_map:
            print(f"[llm4cs_rar] Resuming generation: {len(q_map)}/{len(tasks)} tasks already completed.")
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
            gen = generate_rar_samples(client=client, task=task, config=config)
            first_rewrite = gen.samples[0].rewrite if gen.samples else task["current_query"]
            rec = QueryRecord(
                task_id=task["task_id"],
                domain=task.get("domain", ""),
                query=first_rewrite,
                method=f"llm4cs_rar_{config.aggregation}",
                latency_ms=gen.latency_ms,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                extra={
                    "raw_query": task.get("current_query", ""),
                    "model": gen.model,
                    "n_samples": len(gen.samples),
                    "temperature": config.temperature,
                    "samples": [s.to_dict() for s in gen.samples],
                },
            ).to_dict()
            with io_lock:
                q_map[task["task_id"]] = rec
                append_jsonl(q_out, rec)

        if args.workers <= 1:
            for t in tqdm(pending_gen, desc="LLM4CS-RAR[gen]"):
                _gen_one(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_gen_one, t) for t in pending_gen]
                for fut in tqdm(
                    concurrent.futures.as_completed(futs),
                    total=len(futs),
                    desc="LLM4CS-RAR[gen]",
                ):
                    fut.result()

    # ---------------- Stage 2: Vector Aggregation + Dense Retrieval (+ Optional Rerank) ----------------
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

    dense_label = f"llm4cs_rar_{config.aggregation}_bge_top{config.top_k}"
    rerank_tag = (args.reranker_model or "").rstrip("/").split("/")[-1]
    rerank_label = f"{dense_label}_rerank_{rerank_tag}"

    dense_map: Dict[str, Dict[str, Any]] = {}
    rerank_map: Dict[str, Dict[str, Any]] = {}

    def _run_domain(dom_tasks: List[Dict[str, Any]], retriever: Any, desc: str) -> None:
        for task in tqdm(dom_tasks, desc=desc):
            tid = task["task_id"]
            dom = task.get("domain", "")
            qrec = q_map[tid]
            samples = qrec.get("extra", {}).get("samples", [])
            q_lat = float(qrec.get("latency_ms", 0.0) or 0.0)
            consensus_q, dense_passages, reranked_passages, dense_ms, rr_ms = retrieve_rar_for_task(
                samples=samples,
                fallback_query=task.get("current_query", ""),
                retriever=retriever,
                reranker=reranker,
                config=config,
            )
            # Update canonical query to the consensus rewrite chosen by aggregation
            qrec["query"] = consensus_q
            qrec.setdefault("extra", {})["aggregation"] = config.aggregation
            qrec["extra"]["consensus_rewrite"] = consensus_q

            dense_map[tid] = RetrievedRecord(
                task_id=tid,
                domain=dom,
                query=consensus_q,
                retriever_name=dense_label,
                retrieved_passages=dense_passages,
                latency_ms=round(dense_ms, 3),
                query_latency_ms=round(q_lat, 2),
                extra={"aggregation": config.aggregation, "n_samples": len(samples)},
            ).to_dict()

            if rerank_out is not None and reranked_passages is not None:
                rerank_map[tid] = RetrievedRecord(
                    task_id=tid,
                    domain=dom,
                    query=consensus_q,
                    retriever_name=rerank_label,
                    retrieved_passages=reranked_passages,
                    latency_ms=round(dense_ms + rr_ms, 3),
                    query_latency_ms=round(q_lat, 2),
                    extra={
                        "aggregation": config.aggregation,
                        "n_samples": len(samples),
                        "dense_latency_ms": round(dense_ms, 3),
                        "rerank_latency_ms": round(rr_ms, 3),
                    },
                ).to_dict()

    if args.corpus_path:
        retriever = pool.load(index_root, Path(args.corpus_path))
        _run_domain(tasks, retriever, f"LLM4CS-RAR[{config.aggregation}]")
    else:
        data_root = Path(args.data_root)
        for dom, dom_tasks in group_tasks_by_domain(tasks):
            retriever = pool.load(index_root / dom, data_root / dom / "corpus_passages.jsonl")
            _run_domain(dom_tasks, retriever, f"LLM4CS-RAR[{config.aggregation}|{dom}]")

    ordered_q = write_ordered_jsonl(q_out, tasks, q_map)
    ordered_dense = write_ordered_jsonl(dense_out, tasks, dense_map)
    if rerank_out is not None:
        write_ordered_jsonl(rerank_out, tasks, rerank_map)

    # Diagnostics
    total_samples = 0
    parse_ok_samples = 0
    nonempty_resp_samples = 0
    for qr in ordered_q:
        for s in qr.get("extra", {}).get("samples", []):
            total_samples += 1
            if s.get("parse_ok"):
                parse_ok_samples += 1
            if (s.get("response") or "").strip():
                nonempty_resp_samples += 1

    mean_q_lat = sum(r["latency_ms"] for r in ordered_q) / max(1, len(ordered_q))
    mean_d_lat = sum(r["latency_ms"] for r in ordered_dense) / max(1, len(ordered_dense))
    mean_rr_lat = (
        sum(rerank_map[t["task_id"]]["latency_ms"] for t in tasks) / max(1, len(tasks))
        if rerank_map
        else 0.0
    )
    stats = {
        "method": f"llm4cs_rar_{config.aggregation}",
        "num_tasks": len(ordered_q),
        "total_samples": total_samples,
        "sample_parse_ok_rate": round(parse_ok_samples / max(1, total_samples), 4),
        "nonempty_response_rate": round(nonempty_resp_samples / max(1, total_samples), 4),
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
            "n_samples": config.n_samples,
            "temperature": config.temperature,
            "aggregation": config.aggregation,
            "response_weight": config.response_weight,
            "response_as_query": config.response_as_query,
            "coarse_k": config.coarse_k,
            "top_k": config.top_k,
            "max_history_messages": config.max_history_messages,
            "skip_turn1": config.skip_turn1,
        },
    }
    if args.stats_output:
        write_json(args.stats_output, stats)

    print(
        f"[llm4cs_rar] Finished {len(ordered_q)} tasks -> {q_out}\n"
        f"  Sample parse OK: {stats['sample_parse_ok_rate']:.2%}, "
        f"Non-empty responses: {stats['nonempty_response_rate']:.2%}\n"
        f"  Mean latency: gen={mean_q_lat:.1f}ms, dense={mean_d_lat:.1f}ms, "
        f"dense+rerank={mean_rr_lat:.1f}ms"
    )


if __name__ == "__main__":
    main()
