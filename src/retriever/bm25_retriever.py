"""BM25 sparse retriever (CPU-friendly, zero GPU required, fast local baseline)."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from src.io_utils import iter_jsonl, read_jsonl, write_jsonl
from src.retriever.base import BaseRetriever
from src.schemas import RetrievedPassage

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._bm25: Optional[BM25Okapi] = None
        self._passages: List[Dict[str, Any]] = []

    def build_index(self, corpus_path: Path) -> None:
        self._passages = []
        tokenized_corpus: List[List[str]] = []
        for rec in iter_jsonl(corpus_path):
            title = rec.get("title", "")
            text = rec.get("text", "")
            full_text = f"{title} {text}".strip() if title else text
            tokenized_corpus.append(tokenize(full_text))
            self._passages.append(
                {
                    "passage_id": rec["passage_id"],
                    "doc_id": rec.get("doc_id", ""),
                    "title": title,
                    "text": text,
                }
            )
        self._bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)

    def save_index(self, index_dir: Path) -> None:
        if self._bm25 is None:
            raise RuntimeError("Index not built; call build_index() first.")
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump({"bm25": self._bm25, "k1": self.k1, "b": self.b}, f)
        write_jsonl(index_dir / "passages.jsonl", self._passages)

    def load_index(self, index_dir: Path) -> None:
        with (index_dir / "bm25.pkl").open("rb") as f:
            state = pickle.load(f)
        self._bm25 = state["bm25"]
        self.k1 = state.get("k1", self.k1)
        self.b = state.get("b", self.b)
        self._passages = read_jsonl(index_dir / "passages.jsonl")

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._bm25 is None:
            raise RuntimeError("Index not loaded; call build_index() or load_index() first.")
        q_tokens = tokenize(query)
        if not q_tokens or not self._passages:
            return []
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_idx, start=1):
            p = self._passages[int(idx)]
            results.append(
                RetrievedPassage(
                    passage_id=p["passage_id"],
                    doc_id=p.get("doc_id", ""),
                    score=round(float(scores[int(idx)]), 6),
                    rank=rank,
                    title=p.get("title", ""),
                    text=p.get("text", ""),
                ).to_dict()
            )
        return results
