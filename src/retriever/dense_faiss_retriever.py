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
from src.retriever.reranker import thresholded_contrastive_scores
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
        self._pid_to_idx: Dict[str, int] = {}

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
        self._pid_to_idx = {p["passage_id"]: idx for idx, p in enumerate(self._passages)}

    def get_passage_vectors(self, passage_ids: List[str]) -> Optional[np.ndarray]:
        """Reconstruct normalized FAISS vectors for the given passage_ids in O(1) each."""
        if self._index is None or not passage_ids:
            return None
        if not self._pid_to_idx and self._passages:
            self._pid_to_idx = {p["passage_id"]: idx for idx, p in enumerate(self._passages)}
        vecs = []
        for pid in passage_ids:
            idx = self._pid_to_idx.get(pid)
            if idx is not None:
                vecs.append(self._index.reconstruct(idx))
        if not vecs:
            return None
        return np.vstack(vecs).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized float32 vector of shape `(1, dim)`."""
        model = self._ensure_model()
        q_text = f"{self.query_instruction}{query}" if self.query_instruction else query
        return model.encode(
            [q_text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._index is None:
            raise RuntimeError("Index not loaded; call build_index() or load_index() first.")
        q_emb = self.encode_query(query)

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

    def retrieve_contrastive(
        self,
        pos_query: str,
        neg_query: str = "",
        top_k: int = 30,
        coarse_k: int = 100,
        lam: float = 0.0,
        gamma: float = 0.65,
        aux_pos_query: str = "",
        aux_weight: float = 0.98,
        neg_ortho_threshold: float = 0.78,
        anchor_passage_ids: Optional[List[str]] = None,
        anchor_eta: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Retrieve `coarse_k` candidates with `pos_query`, optionally fused with:
          - `aux_pos_query` (Dual-View text query expansion), and/or
          - `anchor_passage_ids` with `anchor_eta > 0` (Rocchio Evidence-Anchored dense vector:
            `e_anc = norm((1 - eta) * e(q+) + eta * mean(e(D_{t-1}^gated)))`).
        Then optionally applies orthogonality-guarded thresholded contrastive differential
        scoring against `neg_query`:
            s_coarse(d) = s_pos(d) - lam * max(0, sim(e(q-), e(d)) - gamma)
        """
        if self._index is None:
            raise RuntimeError("Index not loaded; call build_index() or load_index() first.")

        q_pos_emb = self.encode_query(pos_query)
        k_search = min(max(coarse_k, top_k), len(self._passages))
        scores, indices = self._index.search(q_pos_emb, k_search)

        cand_pos_map: Dict[int, float] = {}
        for sc, idx in zip(scores[0], indices[0]):
            i = int(idx)
            if i >= 0:
                cand_pos_map[i] = float(sc)

        aux_clean = (aux_pos_query or "").strip()
        if aux_clean and aux_clean.lower() != (pos_query or "").strip().lower():
            q_aux_emb = self.encode_query(aux_clean)
            aux_scores, aux_indices = self._index.search(q_aux_emb, k_search)
            for sc, idx in zip(aux_scores[0], aux_indices[0]):
                i = int(idx)
                if i < 0:
                    continue
                weighted_sc = float(aux_weight) * float(sc)
                if i not in cand_pos_map or weighted_sc > cand_pos_map[i]:
                    cand_pos_map[i] = weighted_sc

        if anchor_passage_ids and anchor_eta > 0.0:
            anc_vecs = self.get_passage_vectors(anchor_passage_ids)
            if anc_vecs is not None and len(anc_vecs) > 0:
                mean_anc = np.mean(anc_vecs, axis=0, keepdims=True)
                anc_norm = float(np.linalg.norm(mean_anc))
                if anc_norm > 1e-8:
                    mean_anc = mean_anc / anc_norm
                    blended = (1.0 - float(anchor_eta)) * q_pos_emb + float(anchor_eta) * mean_anc
                    blended = (blended / max(1e-8, float(np.linalg.norm(blended)))).astype(np.float32)
                    b_scores, b_indices = self._index.search(blended, k_search)
                    for sc, idx in zip(b_scores[0], b_indices[0]):
                        i = int(idx)
                        if i < 0:
                            continue
                        weighted_sc = float(aux_weight) * float(sc)
                        if i not in cand_pos_map or weighted_sc > cand_pos_map[i]:
                            cand_pos_map[i] = weighted_sc

        if not cand_pos_map:
            return []

        valid_pairs = list(cand_pos_map.items())
        pos_scores = [sc for _, sc in valid_pairs]

        use_neg = bool(neg_query and neg_query.strip()) and lam > 0.0
        neg_scores: Optional[List[float]] = None
        neg_guard_triggered = False

        if use_neg:
            q_neg_emb = self.encode_query(neg_query.strip())[0]  # (dim,)
            pos_neg_sim = float(np.dot(q_pos_emb[0], q_neg_emb))
            if pos_neg_sim >= neg_ortho_threshold:
                use_neg = False
                neg_guard_triggered = True
            else:
                cand_vecs = np.vstack([self._index.reconstruct(idx) for idx, _ in valid_pairs])
                neg_sims = cand_vecs @ q_neg_emb
                neg_scores = [float(x) for x in neg_sims]

        final_scores = thresholded_contrastive_scores(
            pos_scores=pos_scores,
            neg_scores=neg_scores,
            lam=lam if use_neg else 0.0,
            gamma=gamma,
        )

        order = sorted(
            range(len(valid_pairs)),
            key=lambda i: (final_scores[i], pos_scores[i]),
            reverse=True,
        )

        results: List[Dict[str, Any]] = []
        for rank, i in enumerate(order[:top_k], start=1):
            idx, pos_sc = valid_pairs[i]
            p = self._passages[idx]
            rec = RetrievedPassage(
                passage_id=p["passage_id"],
                doc_id=p.get("doc_id", ""),
                score=round(float(final_scores[i]), 6),
                rank=rank,
                title=p.get("title", ""),
                text=p.get("text", ""),
            ).to_dict()
            rec["coarse_pos_score"] = round(float(pos_sc), 6)
            rec["coarse_neg_score"] = round(float(neg_scores[i]), 6) if neg_scores is not None else 0.0
            rec["neg_guard_triggered"] = neg_guard_triggered
            results.append(rec)
        return results
