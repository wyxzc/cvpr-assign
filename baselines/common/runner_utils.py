"""Shared utilities for standalone baseline reproductions on MT-RAG.

Reuses the existing environment, processed datasets, pre-built FAISS indexes,
Cross-Encoder reranker, and JSONL schema contracts in read-only fashion without
modifying any files in `src/`.
"""

from __future__ import annotations

import collections
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.io_utils import read_jsonl, write_jsonl
from src.retriever.dense_faiss_retriever import DenseFaissRetriever
from src.retriever.reranker import CrossEncoderReranker
from src.schemas import RetrievedPassage

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)

DEFAULT_EMBED_MODEL = "/home/yuxin/.cache/modelscope/hub/models/BAAI/bge-large-en-v1.5"
DEFAULT_RERANK_MODEL = "/mnt/conda/yuxin/model/bge-reranker-v2-m3"
DEFAULT_INDEX_DIR = "indexes/bge_large_en_v15"
DEFAULT_DATA_ROOT = "data/processed"


def strip_thinking(text: str) -> str:
    """Remove any stray `<think>...</think>` blocks emitted by Qwen3 models."""
    return THINK_TAG_RE.sub("", text or "").strip()


def format_history_block(
    history: List[Dict[str, str]],
    max_history_messages: int = 6,
    max_turn_chars: int = 500,
) -> str:
    """Format conversation history identically to existing MT-RAG query builders."""
    recent = (
        history[-max_history_messages:]
        if max_history_messages > 0
        else list(history)
    )
    if not recent:
        return "(None)"
    lines: List[str] = []
    for turn in recent:
        role = "User" if turn.get("role") == "user" else "Assistant"
        text = " ".join((turn.get("text") or "").split())
        if max_turn_chars > 0 and len(text) > max_turn_chars:
            text = text[:max_turn_chars].rsplit(" ", 1)[0] + "..."
        lines.append(f"{role}: {text}")
    return "\n".join(lines) if lines else "(None)"


class ExtendedDenseRetriever:
    """Thin wrapper around `DenseFaissRetriever` adding multi-text encoding and vector search.

    Avoids modifying `src/retriever/dense_faiss_retriever.py` while reusing its
    FAISS indexes, passage metadata, and loaded SentenceTransformer model.
    """

    def __init__(self, inner: DenseFaissRetriever) -> None:
        self.inner = inner

    @property
    def query_instruction(self) -> str:
        return self.inner.query_instruction

    def encode_texts(self, texts: Sequence[str], is_query: bool = True) -> np.ndarray:
        """Encode one or more strings into L2-normalized float32 embeddings `(N, dim)`."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self.inner._ensure_model()
        prefix = self.inner.query_instruction if (is_query and self.inner.query_instruction) else ""
        prepared = [f"{prefix}{t}" if prefix else str(t) for t in texts]
        embs = model.encode(
            prepared,
            batch_size=min(len(prepared), max(1, self.inner.batch_size)),
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        if embs.ndim == 1:
            embs = embs[None, :]
        return embs

    def search_by_vector(self, vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search the loaded FAISS index directly with a 1D or `(1, dim)` L2-normalized vector."""
        if self.inner._index is None:
            raise RuntimeError("FAISS index is not loaded.")
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec[None, :]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm

        k = min(top_k, len(self.inner._passages))
        scores, indices = self.inner._index.search(vec, k)
        results: List[Dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            i = int(idx)
            if i < 0:
                continue
            p = self.inner._passages[i]
            results.append(
                RetrievedPassage(
                    passage_id=p["passage_id"],
                    doc_id=p.get("doc_id", ""),
                    score=round(float(score), 6),
                    rank=rank,
                    title=p.get("title", ""),
                    text=p.get("text", ""),
                ).to_dict()
            )
        return results

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.inner.retrieve(query, top_k=top_k)


class LockedObject:
    """Thread-safe proxy for sharing GPU retriever/reranker across worker threads."""

    def __init__(self, inner: Any, lock: threading.Lock) -> None:
        self._inner = inner
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return _wrapped


class DomainRetrieverPool:
    """Loads per-domain FAISS indexes while sharing a single BGE encoder instance on GPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        device: Optional[str] = None,
        batch_size: int = 128,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._shared_model = None

    def load(self, index_dir: Path, corpus_path: Optional[Path] = None) -> ExtendedDenseRetriever:
        ret = DenseFaissRetriever(
            model_name=self.model_name,
            device=self.device,
            batch_size=self.batch_size,
        )
        if self._shared_model is not None:
            ret._model = self._shared_model
        if (index_dir / "index.faiss").exists():
            t0 = time.perf_counter()
            ret.load_index(index_dir)
            print(
                f"[baselines] Loaded FAISS index from {index_dir} "
                f"({len(ret._passages)} passages, {time.perf_counter() - t0:.2f}s)."
            )
        elif corpus_path is not None:
            t0 = time.perf_counter()
            ret.build_index(corpus_path)
            ret.save_index(index_dir)
            print(f"[baselines] Built FAISS index at {index_dir} ({time.perf_counter() - t0:.2f}s).")
        else:
            raise FileNotFoundError(
                f"FAISS index not found at {index_dir} and no corpus_path provided."
            )
        self._shared_model = ret._ensure_model()
        return ExtendedDenseRetriever(ret)


def load_reranker(
    reranker_model: Optional[str],
    device: Optional[str] = None,
    batch_size: int = 32,
) -> Optional[CrossEncoderReranker]:
    if not reranker_model or reranker_model.strip().lower() == "none":
        return None
    return CrossEncoderReranker(
        model_name=reranker_model,
        device=device,
        batch_size=batch_size,
    )


def load_completed_records(
    path: Path,
    valid_task_ids: set[str],
) -> Dict[str, Dict[str, Any]]:
    """Load already-finished records for safe task-level resuming."""
    if not path.exists():
        return {}
    kept: Dict[str, Dict[str, Any]] = {}
    for rec in read_jsonl(path):
        tid = rec.get("task_id")
        if isinstance(tid, str) and tid in valid_task_ids:
            kept[tid] = rec
    return kept


def group_tasks_by_domain(
    tasks: List[Dict[str, Any]],
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in tasks:
        by_dom[t.get("domain", "default")].append(t)
    return sorted(by_dom.items())


def write_ordered_jsonl(
    path: Path,
    tasks: List[Dict[str, Any]],
    record_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    ordered = [record_map[t["task_id"]] for t in tasks if t["task_id"] in record_map]
    write_jsonl(path, ordered)
    return ordered
