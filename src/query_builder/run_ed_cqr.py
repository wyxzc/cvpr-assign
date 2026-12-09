"""CLI runner for training-free ED-CQR + Cross-Encoder Reranking.

Runs the coupled multi-turn conversational loop per conversation while outputting
standard project-contract JSONL files (`queries_*.jsonl` and `retrieved_*.jsonl`)
that plug directly into `src.evaluator.run_eval` and `src.generator.run_generate`.

Usage (full 4-domain MT-RAG with local vLLM qwen3-8b + BGE-large + BGE-reranker-v2-m3):
    python -m src.query_builder.run_ed_cqr \
        --conversations data/processed/all/conversations.jsonl \
        --data-root data/processed \
        --index-dir indexes/bge_large_en_v15 \
        --provider vllm --base-url http://localhost:8000/v1 --model qwen3-8b \
        --reranker-model BAAI/bge-reranker-v2-m3 \
        --queries-output results/ed_cqr/queries_ed_cqr.jsonl \
        --retrieved-output results/ed_cqr/retrieved_ed_cqr.jsonl \
        --resume
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tqdm import tqdm

from src.io_utils import append_jsonl, read_jsonl, write_json, write_jsonl
from src.llm_client import OpenAICompatClient
from src.query_builder.ed_cqr import EDCQRConfig, EDCQRConversationRunner
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.dense_faiss_retriever import DenseFaissRetriever
from src.retriever.reranker import CrossEncoderReranker


def _load_existing_by_conv(
    queries_path: Path,
    retrieved_path: Path,
    conv_id_by_task: Dict[str, str],
    expected_turns_by_conv: Dict[str, Set[str]],
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Set[str]]:
    """Load completed conversations for safe conversation-level resuming."""
    if not queries_path.exists() or not retrieved_path.exists():
        return {}, {}, set()

    q_recs = {r["task_id"]: r for r in read_jsonl(queries_path)}
    r_recs = {r["task_id"]: r for r in read_jsonl(retrieved_path)}

    completed_convs: Set[str] = set()
    kept_q: Dict[str, Dict[str, Any]] = {}
    kept_r: Dict[str, Dict[str, Any]] = {}

    for conv_id, tids in expected_turns_by_conv.items():
        if all(tid in q_recs and tid in r_recs for tid in tids):
            completed_convs.add(conv_id)
            for tid in tids:
                kept_q[tid] = q_recs[tid]
                kept_r[tid] = r_recs[tid]

    # Rewrite partial trailing lines if any incomplete conv existed
    if len(kept_q) != len(q_recs) or len(kept_r) != len(r_recs):
        write_jsonl(queries_path, list(kept_q.values()))
        write_jsonl(retrieved_path, list(kept_r.values()))

    return kept_q, kept_r, completed_convs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run training-free ED-CQR + Cross-Encoder Reranking on MT-RAG."
    )
    # Data & index args
    parser.add_argument("--conversations", required=True, help="Input conversations.jsonl path.")
    parser.add_argument("--retriever", default="dense", choices=["dense", "bm25"])
    parser.add_argument("--model-name", default="BAAI/bge-large-en-v1.5", help="Dense embedding model.")
    parser.add_argument("--device", default=None, help="Device for dense retriever (e.g. cuda:0).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--corpus-path", default=None, help="Single corpus JSONL (for smoke_govt).")
    parser.add_argument("--data-root", default=None, help="Processed data root for multi-domain routing.")
    parser.add_argument("--index-dir", required=True, help="Directory containing pre-built FAISS/BM25 index.")

    # Reranker args
    parser.add_argument(
        "--reranker-model",
        default="BAAI/bge-reranker-v2-m3",
        help="Cross-Encoder reranker model name or local path (pass 'none' to disable).",
    )
    parser.add_argument("--reranker-device", default=None, help="Device for reranker (defaults to --device).")
    parser.add_argument("--rerank-batch-size", type=int, default=32)

    # LLM args
    parser.add_argument("--provider", default="vllm", help="LLM provider (vllm, deepseek, openai, dashscope).")
    parser.add_argument("--model", default="qwen3-8b", help="LLM model name for ED-CQR rewriter.")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model thinking (disabled by default).")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-history-messages", type=int, default=6)

    # ED-CQR hyperparameters & ablation switches
    parser.add_argument("--coarse-k", type=int, default=100)
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--conf-threshold", type=float, default=0.65)
    parser.add_argument("--max-evidence-passages", type=int, default=2)
    parser.add_argument("--max-evidence-chars", type=int, default=700)
    parser.add_argument("--gamma-coarse", type=float, default=0.65)
    parser.add_argument("--gamma-rerank", type=float, default=0.55)
    parser.add_argument("--lambda-coarse-pivot", type=float, default=0.20)
    parser.add_argument("--lambda-coarse-exclusion", type=float, default=0.30)
    parser.add_argument("--lambda-rerank-pivot", type=float, default=0.12)
    parser.add_argument("--lambda-rerank-exclusion", type=float, default=0.20)
    parser.add_argument("--neg-ortho-threshold", type=float, default=0.78)
    parser.add_argument("--aux-coarse-weight", type=float, default=0.98)
    parser.add_argument("--aux-rerank-weight", type=float, default=0.95)

    parser.add_argument(
        "--evidence-mode",
        default="attract_repel",
        choices=["attract_repel", "prompt", "none"],
        help="How cross-turn evidence anchoring is applied (attract_repel=zero-contamination vector+title anchoring).",
    )
    parser.add_argument("--anchor-eta", type=float, default=0.18, help="Rocchio vector anchor blend weight on Drill-down.")
    parser.add_argument("--title-anchor-threshold", type=float, default=0.80, help="Min rerank prob for title-anchored dual-view.")
    parser.add_argument("--disable-evidence-memory", action="store_true", help="Ablation: disable Module 1.")
    parser.add_argument("--disable-confidence-gate", action="store_true", help="Ablation: disable confidence gate.")
    parser.add_argument("--enable-dual-view", action="store_true", help="Enable optional title/prompt dual-view query expansion.")
    parser.add_argument("--disable-dual-view", action="store_true", help="Explicitly disable dual-view query expansion (default).")
    parser.add_argument(
        "--reuse-queries",
        default=None,
        help="Optional existing queries_*.jsonl to replay LLM outputs without re-calling the LLM (fast controlled ablations).",
    )
    parser.add_argument(
        "--negative-stage",
        default="both",
        choices=["both", "coarse", "rerank", "none"],
        help="Where to apply thresholded negative differential scoring.",
    )
    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Ablation: disable thresholding (raw subtraction, gamma=0 / -1).",
    )
    parser.add_argument("--method-name", default="ed_cqr")
    parser.add_argument("--retriever-label", default=None)

    # Outputs & execution
    parser.add_argument("--queries-output", required=True)
    parser.add_argument("--retrieved-output", required=True)
    parser.add_argument("--stats-output", default=None, help="Optional JSON path for ED-CQR diagnostics.")
    parser.add_argument("--limit-convs", type=int, default=0, help="Optional limit on number of conversations.")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent conversations (LLM requests overlap via vLLM batching; GPU retrieval/rerank is lock-serialized).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume at conversation granularity.")
    args = parser.parse_args()

    if not args.corpus_path and not args.data_root:
        parser.error("Provide either --corpus-path or --data-root.")

    all_tasks = read_jsonl(args.conversations)

    # Group by conversation preserving first-seen conversation order
    convs_in_order: List[str] = []
    tasks_by_conv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in all_tasks:
        cid = t["conv_id"]
        if cid not in tasks_by_conv:
            convs_in_order.append(cid)
        tasks_by_conv[cid].append(t)

    if args.limit_convs > 0:
        convs_in_order = convs_in_order[: args.limit_convs]
        allowed = set(convs_in_order)
        tasks = [t for t in all_tasks if t["conv_id"] in allowed]
    else:
        tasks = all_tasks

    expected_turns_by_conv = {
        cid: {t["task_id"] for t in tasks_by_conv[cid]} for cid in convs_in_order
    }
    conv_id_by_task = {t["task_id"]: t["conv_id"] for t in tasks}

    q_out = Path(args.queries_output)
    r_out = Path(args.retrieved_output)
    q_out.parent.mkdir(parents=True, exist_ok=True)
    r_out.parent.mkdir(parents=True, exist_ok=True)

    done_q: Dict[str, Dict[str, Any]] = {}
    done_r: Dict[str, Dict[str, Any]] = {}
    completed_convs: Set[str] = set()

    if args.resume:
        done_q, done_r, completed_convs = _load_existing_by_conv(
            q_out, r_out, conv_id_by_task, expected_turns_by_conv
        )
        if completed_convs:
            print(
                f"[ed_cqr] Resuming: {len(completed_convs)}/{len(convs_in_order)} conversations "
                f"({len(done_q)} turns) already completed."
            )
    else:
        if q_out.exists():
            q_out.unlink()
        if r_out.exists():
            r_out.unlink()

    config = EDCQRConfig(
        coarse_k=args.coarse_k,
        rerank_k=args.rerank_k,
        top_k=args.top_k,
        evidence_mode="none" if args.disable_evidence_memory else args.evidence_mode,
        use_evidence_memory=(not args.disable_evidence_memory) and (args.evidence_mode != "none"),
        use_confidence_gate=not args.disable_confidence_gate,
        conf_threshold=args.conf_threshold,
        max_evidence_passages=args.max_evidence_passages,
        max_evidence_chars=args.max_evidence_chars,
        use_dual_view=bool(args.enable_dual_view) and not bool(args.disable_dual_view),
        aux_coarse_weight=args.aux_coarse_weight,
        aux_rerank_weight=args.aux_rerank_weight,
        anchor_eta=args.anchor_eta,
        title_anchor_threshold=args.title_anchor_threshold,
        negative_stage=args.negative_stage,
        use_threshold=not args.no_threshold,
        gamma_coarse=args.gamma_coarse,
        gamma_rerank=args.gamma_rerank,
        lambda_coarse_pivot=args.lambda_coarse_pivot,
        lambda_coarse_exclusion=args.lambda_coarse_exclusion,
        lambda_rerank_pivot=args.lambda_rerank_pivot,
        lambda_rerank_exclusion=args.lambda_rerank_exclusion,
        neg_ortho_threshold=args.neg_ortho_threshold,
        max_history_messages=args.max_history_messages,
        disable_thinking=not args.enable_thinking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        method_name=args.method_name,
    )

    reranker: Optional[CrossEncoderReranker] = None
    if args.reranker_model and args.reranker_model.lower() != "none":
        reranker = CrossEncoderReranker(
            model_name=args.reranker_model,
            device=args.reranker_device or args.device,
            batch_size=args.rerank_batch_size,
        )

    retriever_label = args.retriever_label or (
        f"{args.method_name}_{args.retriever}_top{args.top_k}"
        + (
            f"_rerank_{args.reranker_model.rstrip('/').split('/')[-1]}"
            if reranker is not None
            else ""
        )
    )

    reused_queries: Optional[Dict[str, Dict[str, Any]]] = None
    if args.reuse_queries:
        reused_queries = {r["task_id"]: r for r in read_jsonl(args.reuse_queries)}
        client = None
        print(f"[ed_cqr] Replaying {len(reused_queries)} cached LLM query outputs from {args.reuse_queries}.")
    else:
        client = OpenAICompatClient(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )

    index_root = Path(args.index_dir)

    # Share a single DenseFaissRetriever embedding model across domains to avoid repeated GPU loads
    shared_dense_model = None

    def _load_retriever(corpus_path: Path, idx_dir: Path):
        nonlocal shared_dense_model
        if args.retriever == "bm25":
            ret = BM25Retriever()
            if (idx_dir / "bm25.pkl").exists():
                ret.load_index(idx_dir)
            else:
                ret.build_index(corpus_path)
                ret.save_index(idx_dir)
            return ret
        ret = DenseFaissRetriever(
            model_name=args.model_name,
            device=args.device,
            batch_size=args.batch_size,
        )
        if shared_dense_model is not None:
            ret._model = shared_dense_model
        if (idx_dir / "index.faiss").exists():
            t0 = time.perf_counter()
            ret.load_index(idx_dir)
            print(f"[ed_cqr] Loaded FAISS index from {idx_dir} ({time.perf_counter() - t0:.2f}s).")
        else:
            ret.build_index(corpus_path)
            ret.save_index(idx_dir)
        shared_dense_model = ret._ensure_model()
        return ret

    # Group pending conversations by domain
    pending_by_domain: Dict[str, List[str]] = collections.defaultdict(list)
    for cid in convs_in_order:
        if cid in completed_convs:
            continue
        dom = tasks_by_conv[cid][0].get("domain", "default")
        pending_by_domain[dom].append(cid)

    class _LockedRetriever:
        def __init__(self, inner: Any, lock: threading.Lock) -> None:
            self._inner = inner
            self._lock = lock

        def retrieve(self, *a, **kw):
            with self._lock:
                return self._inner.retrieve(*a, **kw)

        def retrieve_contrastive(self, *a, **kw):
            with self._lock:
                return self._inner.retrieve_contrastive(*a, **kw)

    class _LockedReranker:
        def __init__(self, inner: Any, lock: threading.Lock) -> None:
            self._inner = inner
            self._lock = lock
            self.model_name = inner.model_name

        def rerank(self, *a, **kw):
            with self._lock:
                return self._inner.rerank(*a, **kw)

    def _run_conv_batch(
        conv_ids: List[str],
        retriever_obj: Any,
        desc: str,
    ) -> None:
        gpu_lock = threading.Lock()
        io_lock = threading.Lock()
        wrapped_ret = _LockedRetriever(retriever_obj, gpu_lock) if args.workers > 1 else retriever_obj
        wrapped_rr = (
            _LockedReranker(reranker, gpu_lock)
            if (reranker is not None and args.workers > 1)
            else reranker
        )
        runner = EDCQRConversationRunner(
            client=client,
            retriever=wrapped_ret,
            reranker=wrapped_rr,
            config=config,
            retriever_label=retriever_label,
        )

        def _process_one(cid: str) -> None:
            q_list, r_list = runner.run_conversation(
                tasks_by_conv[cid], reused_queries=reused_queries
            )
            with io_lock:
                for qr in q_list:
                    done_q[qr["task_id"]] = qr
                    append_jsonl(q_out, qr)
                for rr in r_list:
                    done_r[rr["task_id"]] = rr
                    append_jsonl(r_out, rr)

        if args.workers <= 1:
            for cid in tqdm(conv_ids, desc=desc):
                _process_one(cid)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_process_one, cid) for cid in conv_ids]
                for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=desc):
                    fut.result()

    if args.corpus_path:
        retriever = _load_retriever(Path(args.corpus_path), index_root)
        pending_convs = [cid for cid in convs_in_order if cid not in completed_convs]
        _run_conv_batch(pending_convs, retriever, f"ED-CQR[{args.method_name}]")
    else:
        data_root = Path(args.data_root)
        for dom, dom_convs in sorted(pending_by_domain.items()):
            retriever = _load_retriever(
                data_root / dom / "corpus_passages.jsonl",
                index_root / dom,
            )
            _run_conv_batch(dom_convs, retriever, f"ED-CQR[{args.method_name}|{dom}]")

    # Write final outputs strictly preserving input task ordering
    ordered_q = [done_q[t["task_id"]] for t in tasks]
    ordered_r = [done_r[t["task_id"]] for t in tasks]
    write_jsonl(q_out, ordered_q)
    write_jsonl(r_out, ordered_r)

    # Diagnostics summary
    trans_counts: Dict[str, int] = collections.Counter()
    non_t1_total = 0
    parse_ok_count = 0
    gated_nonempty = 0
    neg_active = 0
    anc_active = 0
    for qr in ordered_q:
        ex = qr.get("extra", {})
        trans_counts[ex.get("transition", "Unknown")] += 1
        if not ex.get("skipped_turn1"):
            non_t1_total += 1
            if ex.get("parse_ok"):
                parse_ok_count += 1
            if int(ex.get("num_prev_gated_evidence", 0)) > 0:
                gated_nonempty += 1
            if ex.get("negative_query"):
                neg_active += 1
            if ex.get("anchored_query"):
                anc_active += 1

    mean_q_lat = sum(r["latency_ms"] for r in ordered_q) / max(1, len(ordered_q))
    mean_r_lat = sum(r["latency_ms"] for r in ordered_r) / max(1, len(ordered_r))
    stats = {
        "method_name": args.method_name,
        "num_tasks": len(ordered_q),
        "num_multi_turn": non_t1_total,
        "transition_counts": dict(trans_counts),
        "json_parse_ok_rate": round(parse_ok_count / max(1, non_t1_total), 4),
        "prev_gated_evidence_nonempty_rate": round(gated_nonempty / max(1, non_t1_total), 4),
        "anchored_query_active_rate": round(anc_active / max(1, non_t1_total), 4),
        "negative_query_active_rate": round(neg_active / max(1, non_t1_total), 4),
        "mean_query_latency_ms": round(mean_q_lat, 2),
        "mean_retrieval_rerank_latency_ms": round(mean_r_lat, 2),
        "config": {
            "coarse_k": config.coarse_k,
            "rerank_k": config.rerank_k,
            "top_k": config.top_k,
            "use_evidence_memory": config.use_evidence_memory,
            "use_confidence_gate": config.use_confidence_gate,
            "conf_threshold": config.conf_threshold,
            "negative_stage": config.negative_stage,
            "use_threshold": config.use_threshold,
            "gamma_coarse": config.gamma_coarse,
            "gamma_rerank": config.gamma_rerank,
            "lambda_coarse_pivot": config.lambda_coarse_pivot,
            "lambda_coarse_exclusion": config.lambda_coarse_exclusion,
            "lambda_rerank_pivot": config.lambda_rerank_pivot,
            "lambda_rerank_exclusion": config.lambda_rerank_exclusion,
        },
    }
    if args.stats_output:
        write_json(args.stats_output, stats)

    print(
        f"[ed_cqr] Finished {len(ordered_q)} tasks -> {q_out} & {r_out}\n"
        f"  Transitions: {dict(trans_counts)}\n"
        f"  JSON parse OK: {stats['json_parse_ok_rate']:.2%}, "
        f"Prev gated evidence active: {stats['prev_gated_evidence_nonempty_rate']:.2%}, "
        f"Neg query active: {stats['negative_query_active_rate']:.2%}\n"
        f"  Mean latency: query={mean_q_lat:.1f}ms, retrieve+rerank={mean_r_lat:.1f}ms"
    )


if __name__ == "__main__":
    main()
