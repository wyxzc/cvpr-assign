"""Dense vector retriever backed by SentenceTransformers + FAISS.

Default Captain GPU baseline model: `BAAI/bge-large-en-v1.5`.
Install project dependencies with `uv pip install --torch-backend=auto -r requirements.txt`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.io_utils import iter_jsonl, read_jsonl, write_json, write_jsonl
from src.retriever.base import BaseRetriever
from src.schemas import RetrievedPassage

BGE_EN_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _import_dense_deps():
    try:
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "DenseFaissRetriever requires `faiss-cpu` (or `faiss-gpu`) and `sentence-transformers`. "
            "Install them with: uv pip install --torch-backend=auto -r requirements.txt"
        ) from exc
    return faiss, SentenceTransformer


class DenseFaissRetriever(BaseRetriever):
    name = "dense_faiss"

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        batch_size: int = 128,
        query_instruction: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        if query_instruction is None and "bge-" in model_name.lower() and "en-v1.5" in model_name.lower():
            self.query_instruction = BGE_EN_QUERY_INSTRUCTION
        else:
            self.query_instruction = query_instruction or ""

        self._model = None
        self._index = None
        self._passages: List[Dict[str, Any]] = []

    def _ensure_model(self):
        if self._model is None:
            _, SentenceTransformer = _import_dense_deps()
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def build_index(self, corpus_path: Path) -> None:
        faiss, _ = _import_dense_deps()
        model = self._ensure_model()

        self._passages = []
        texts: List[str] = []
        for rec in iter_jsonl(corpus_path):
            title = (rec.get("title") or "").strip()
            text = (rec.get("text") or "").strip()
            full_text = f"{title}\n{text}".strip() if title else text
            texts.append(full_text)
            self._passages.append(
                {
                    "passage_id": rec["passage_id"],
                    "doc_id": rec.get("doc_id", ""),
                    "title": title,
                    "text": text,
                }
            )

        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self._index = index

    def save_index(self, index_dir: Path) -> None:
        faiss, _ = _import_dense_deps()
        if self._index is None:
            raise RuntimeError("Index not built; call build_index() first.")
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_dir / "index.faiss"))
        write_jsonl(index_dir / "passages.jsonl", self._passages)
        write_json(
            index_dir / "meta.json",
            {
                "model_name": self.model_name,
                "query_instruction": self.query_instruction,
                "num_passages": len(self._passages),
            },
        )

    def load_index(self, index_dir: Path) -> None:
        faiss, _ = _import_dense_deps()
        meta_path = index_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model_name = meta.get("model_name", self.model_name)
            self.query_instruction = meta.get("query_instruction", self.query_instruction)
        self._index = faiss.read_index(str(index_dir / "index.faiss"))
        self._passages = read_jsonl(index_dir / "passages.jsonl")

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._index is None:
            raise RuntimeError("Index not loaded; call build_index() or load_index() first.")
        model = self._ensure_model()
        q_text = f"{self.query_instruction}{query}" if self.query_instruction else query
        q_emb = model.encode(
            [q_text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        k = min(top_k, len(self._passages))
        scores, indices = self._index.search(q_emb, k)
        results: List[Dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if int(idx) < 0:
                continue
            p = self._passages[int(idx)]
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
