"""Unified CLI runner for index building and retrieval (`queries_*.jsonl` -> `retrieved_*.jsonl`).

Supports two modes:
  1. Single-corpus mode (`--corpus-path`): All queries search one passage corpus (e.g. `smoke_govt` or single domain).
  2. Multi-domain mode (`--data-root data/processed`): Automatically routes each query to its domain's
     corpus & index (`clapnq`, `cloud`, `fiqa`, `govt`), matching the official MTRAG evaluation setup!

Usage:
    # Build & retrieve on smoke_govt with BM25 (fast CPU)
    python -m src.retriever.run_retrieve \
        --retriever bm25 \
        --corpus-path data/processed/smoke_govt/corpus_passages.jsonl \
        --index-dir indexes/bm25_smoke_govt \
        --queries results/smoke/queries_current_turn.jsonl \
        --top-k 5 \
        --output results/smoke/retrieved_bm25_current.jsonl

    # Build & retrieve across all 4 domains with BGE-large + FAISS (GPU server)
    python -m src.retriever.run_retrieve \
        --retriever dense --model-name BAAI/bge-large-en-v1.5 \
        --data-root data/processed \
        --index-dir indexes/bge_large_en_v15 \
        --queries results/full/queries_current_turn.jsonl \
        --top-k 5 \
        --output results/full/retrieved_bge_large_current.jsonl
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from src.io_utils import read_jsonl, write_jsonl
from src.retriever.base import BaseRetriever
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.dense_faiss_retriever import DenseFaissRetriever
from src.retriever.reranker import CrossEncoderReranker
from src.schemas import RetrievedRecord, normalize_query_record


def _create_retriever(
    retriever_type: str,
    model_name: str,
    device: Optional[str],
    batch_size: int,
) -> BaseRetriever:
    if retriever_type == "bm25":
        return BM25Retriever()
    if retriever_type == "dense":
        return DenseFaissRetriever(
            model_name=model_name, device=device, batch_size=batch_size
        )
    raise ValueError(f"Unsupported retriever='{retriever_type}'. Choose 'bm25' or 'dense'.")


def _index_exists(index_dir: Path, retriever_type: str) -> bool:
    if retriever_type == "bm25":
        return (index_dir / "bm25.pkl").exists() and (index_dir / "passages.jsonl").exists()
    if retriever_type == "dense":
        return (index_dir / "index.faiss").exists() and (index_dir / "passages.jsonl").exists()
    return False


def _load_or_build(
    retriever_type: str,
    corpus_path: Path,
    index_dir: Path,
    model_name: str,
    device: Optional[str],
    batch_size: int,
    rebuild: bool,
) -> BaseRetriever:
    retriever = _create_retriever(retriever_type, model_name, device, batch_size)
    if not rebuild and _index_exists(index_dir, retriever_type):
        t0 = time.perf_counter()
        retriever.load_index(index_dir)
        print(f"[retriever] Loaded cached {retriever_type} index from {index_dir} ({time.perf_counter() - t0:.2f}s).")
    else:
        t0 = time.perf_counter()
        print(f"[retriever] Building {retriever_type} index from {corpus_path} -> {index_dir}...")
        retriever.build_index(corpus_path)
        retriever.save_index(index_dir)
        print(f"[retriever] Built & saved index at {index_dir} ({time.perf_counter() - t0:.2f}s).")
    return retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build index and/or retrieve passages for MTRAG queries.")
    parser.add_argument("--retriever", required=True, choices=["bm25", "dense"], help="Retriever backend.")
    parser.add_argument(
        "--model-name",
        default="BAAI/bge-large-en-v1.5",
        help="HuggingFace embedding model (for --retriever dense).",
    )
    parser.add_argument("--device", default=None, help="Torch device (cuda/mps/cpu, auto if omitted).")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for dense encoding.")
    parser.add_argument(
        "--corpus-path",
        default=None,
        help="Single passage corpus JSONL path (mutually exclusive with --data-root).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Processed data root containing `<domain>/corpus_passages.jsonl` for multi-domain routing.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["clapnq", "cloud", "fiqa", "govt"],
        help="Domains to pre-build when using --build-index-only with --data-root.",
    )
    parser.add_argument("--index-dir", required=True, help="Directory to save/load index files.")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuilding cached indexes.")
    parser.add_argument(
        "--build-index-only",
        action="store_true",
        help="Only build and save the index without running queries.",
    )
    parser.add_argument("--queries", default=None, help="Input queries_*.jsonl path.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of passages to retrieve per query.")
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Optional HuggingFace Cross-Encoder reranker (e.g. BAAI/bge-reranker-v2-m3).",
    )
    parser.add_argument(
        "--coarse-top-k",
        type=int,
        default=30,
        help="Number of coarse candidates fed into the reranker when --reranker-model is set.",
    )
    parser.add_argument(
        "--rerank-batch-size",
        type=int,
        default=32,
        help="Batch size for Cross-Encoder reranking.",
    )
    parser.add_argument(
        "--reranker-device",
        default=None,
        help="Torch device for reranker (defaults to --device or auto).",
    )
    parser.add_argument("--output", default=None, help="Output retrieved_*.jsonl path.")
    parser.add_argument(
        "--retriever-label",
        default=None,
        help="Optional custom label stored in `retriever_name` field.",
    )
    args = parser.parse_args()

    if not args.corpus_path and not args.data_root:
        parser.error("Provide either --corpus-path (single corpus) or --data-root (multi-domain).")

    index_root = Path(args.index_dir)

    # Index-only mode
    if args.build_index_only:
        if args.corpus_path:
            _load_or_build(
                args.retriever,
                Path(args.corpus_path),
                index_root,
                args.model_name,
                args.device,
                args.batch_size,
                rebuild=args.rebuild_index,
            )
        else:
            data_root = Path(args.data_root)
            for dom in args.domains:
                _load_or_build(
                    args.retriever,
                    data_root / dom / "corpus_passages.jsonl",
                    index_root / dom,
                    args.model_name,
                    args.device,
                    args.batch_size,
                    rebuild=args.rebuild_index,
                )
        return

    if not args.queries or not args.output:
        parser.error("--queries and --output are required unless --build-index-only is set.")

    raw_queries = [normalize_query_record(r) for r in read_jsonl(args.queries)]
    reranker: Optional[CrossEncoderReranker] = None
    if args.reranker_model:
        reranker = CrossEncoderReranker(
            model_name=args.reranker_model,
            device=args.reranker_device or args.device,
            batch_size=args.rerank_batch_size,
        )

    base_label = (
        f"bm25_top{args.top_k}"
        if args.retriever == "bm25"
        else f"{args.model_name.split('/')[-1]}_top{args.top_k}"
    )
    if reranker is not None:
        rerank_tag = args.reranker_model.rstrip("/").split("/")[-1]
        base_label = f"{base_label}_rerank_{rerank_tag}"
    label = args.retriever_label or base_label

    fetch_k = max(args.coarse_top_k, args.top_k) if reranker is not None else args.top_k

    retrieved_by_tid: Dict[str, Dict[str, Any]] = {}

    if args.corpus_path:
        retriever = _load_or_build(
            args.retriever,
            Path(args.corpus_path),
            index_root,
            args.model_name,
            args.device,
            args.batch_size,
            rebuild=args.rebuild_index,
        )
        for qrec in tqdm(raw_queries, desc=f"Retrieve[{label}]"):
            t0 = time.perf_counter()
            passages = retriever.retrieve(qrec["query"], top_k=fetch_k)
            if reranker is not None:
                passages = reranker.rerank(qrec["query"], passages, top_k=args.top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_by_tid[qrec["task_id"]] = RetrievedRecord(
                task_id=qrec["task_id"],
                domain=qrec.get("domain", ""),
                query=qrec["query"],
                retriever_name=label,
                retrieved_passages=passages,
                latency_ms=round(latency_ms, 3),
                query_latency_ms=float(qrec.get("latency_ms", 0.0) or 0.0),
            ).to_dict()
    else:
        data_root = Path(args.data_root)
        by_domain: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for qrec in raw_queries:
            dom = qrec.get("domain")
            if not dom:
                raise ValueError(f"Task {qrec['task_id']} missing 'domain' field for multi-domain routing.")
            by_domain[dom].append(qrec)

        for dom, dom_queries in sorted(by_domain.items()):
            retriever = _load_or_build(
                args.retriever,
                data_root / dom / "corpus_passages.jsonl",
                index_root / dom,
                args.model_name,
                args.device,
                args.batch_size,
                rebuild=args.rebuild_index,
            )
            for qrec in tqdm(dom_queries, desc=f"Retrieve[{label}|{dom}]"):
                t0 = time.perf_counter()
                passages = retriever.retrieve(qrec["query"], top_k=fetch_k)
                if reranker is not None:
                    passages = reranker.rerank(qrec["query"], passages, top_k=args.top_k)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                retrieved_by_tid[qrec["task_id"]] = RetrievedRecord(
                    task_id=qrec["task_id"],
                    domain=dom,
                    query=qrec["query"],
                    retriever_name=label,
                    retrieved_passages=passages,
                    latency_ms=round(latency_ms, 3),
                    query_latency_ms=float(qrec.get("latency_ms", 0.0) or 0.0),
                ).to_dict()

    # Preserve input query ordering
    ordered_outputs = [retrieved_by_tid[q["task_id"]] for q in raw_queries]
    write_jsonl(args.output, ordered_outputs)
    mean_lat = sum(r["latency_ms"] for r in ordered_outputs) / max(1, len(ordered_outputs))
    print(
        f"[retriever] Saved {len(ordered_outputs)} results to {args.output} "
        f"(mean latency: {mean_lat:.2f} ms/query)."
    )


if __name__ == "__main__":
    main()
