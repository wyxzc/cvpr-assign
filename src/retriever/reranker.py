"""Training-free Cross-Encoder Reranker and Thresholded Contrastive Differential Scoring.

Supports `BAAI/bge-reranker-v2-m3` (and any HuggingFace sequence classification reranker)
with batched GPU inference, sigmoid confidence normalization, and thresholded negative
suppression to prevent retrieval stagnation on Pivot / Exclusion turns.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sigmoid_array(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def thresholded_contrastive_scores(
    pos_scores: Sequence[float],
    neg_scores: Optional[Sequence[float]],
    lam: float,
    gamma: float,
) -> List[float]:
    """Compute thresholded contrastive differential scores:

        s_final(d) = s_pos(d) - lam * max(0, s_neg(d) - gamma)

    When `lam <= 0` or `neg_scores is None`, returns `pos_scores` unchanged.
    Setting `gamma <= -1e9` (or 0.0 for bounded [0,1] scores) recovers raw subtraction
    for ablation studies.
    """
    pos = [float(s) for s in pos_scores]
    if neg_scores is None or lam <= 0.0:
        return pos
    if len(pos) != len(neg_scores):
        raise ValueError(
            f"Length mismatch: len(pos_scores)={len(pos)} vs len(neg_scores)={len(neg_scores)}"
        )
    out: List[float] = []
    for sp, sn in zip(pos, neg_scores):
        penalty = max(0.0, float(sn) - float(gamma))
        out.append(sp - float(lam) * penalty)
    return out


class BaseReranker:
    """Minimal protocol for rerankers (facilitates unit testing and plug-in models)."""

    model_name: str = "base"

    def score_pairs(self, query: str, passages: Sequence[str]) -> List[float]:
        """Return normalized relevance probabilities in [0, 1] for `(query, passage)` pairs."""
        raise NotImplementedError

    def rerank(
        self,
        pos_query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        neg_query: str = "",
        lam: float = 0.0,
        gamma: float = 0.5,
        aux_pos_query: str = "",
        aux_weight: float = 0.95,
    ) -> List[Dict[str, Any]]:
        """Rerank candidate passage dicts with optional Dual-View Evidence-Anchored fusion
        and thresholded negative suppression:

            p_pos(d)   = max(p(q_base, d), aux_weight * p(q_anc, d))
            s_final(d) = p_pos(d) - lam * max(0, p(q_neg, d) - gamma)

        Each returned passage dict preserves standard `RetrievedPassage` fields (`passage_id`,
        `doc_id`, `score`, `rank`, `title`, `text`) plus diagnostic scores.
        """
        if not candidates:
            return []

        texts = [
            f"{(p.get('title') or '').strip()}\n{(p.get('text') or '').strip()}".strip()
            for p in candidates
        ]
        base_probs = self.score_pairs(pos_query, texts)

        aux_clean = (aux_pos_query or "").strip()
        if aux_clean and aux_clean.lower() != (pos_query or "").strip().lower():
            aux_probs = self.score_pairs(aux_clean, texts)
            pos_probs = [
                max(bp, float(aux_weight) * ap) for bp, ap in zip(base_probs, aux_probs)
            ]
        else:
            aux_probs = None
            pos_probs = base_probs

        use_neg = bool(neg_query and neg_query.strip()) and lam > 0.0
        neg_probs: Optional[List[float]] = (
            self.score_pairs(neg_query.strip(), texts) if use_neg else None
        )
        final_scores = thresholded_contrastive_scores(pos_probs, neg_probs, lam=lam, gamma=gamma)

        ranked_indices = sorted(
            range(len(candidates)),
            key=lambda i: (final_scores[i], pos_probs[i]),
            reverse=True,
        )

        out: List[Dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices[:top_k], start=1):
            base = dict(candidates[idx])
            coarse_score = base.get("coarse_score", base.get("score", 0.0))
            base["coarse_score"] = round(float(coarse_score), 6)
            base["rerank_base_prob"] = round(float(base_probs[idx]), 6)
            base["rerank_anc_prob"] = round(float(aux_probs[idx]), 6) if aux_probs is not None else 0.0
            base["rerank_pos_prob"] = round(float(pos_probs[idx]), 6)
            if neg_probs is not None:
                base["rerank_neg_prob"] = round(float(neg_probs[idx]), 6)
            else:
                base["rerank_neg_prob"] = 0.0
            base["score"] = round(float(final_scores[idx]), 6)
            base["rank"] = rank
            out.append(base)
        return out


class CrossEncoderReranker(BaseReranker):
    """HuggingFace AutoModelForSequenceClassification Cross-Encoder reranker.

    Default model: `BAAI/bge-reranker-v2-m3`.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self._tokenizer = None
        self._model = None
        self._torch_device = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device:
            dev = torch.device(self.device)
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
        self._torch_device = dev

        dtype = torch.float16 if (self.use_fp16 and dev.type == "cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        self._model.to(dev)
        self._model.eval()

    def score_pairs(self, query: str, passages: Sequence[str]) -> List[float]:
        if not passages:
            return []
        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None and self._model is not None and self._torch_device is not None

        all_logits: List[float] = []
        q_clean = (query or "").strip()
        passage_list = [p or "" for p in passages]

        with torch.inference_mode():
            for start in range(0, len(passage_list), self.batch_size):
                batch_passages = passage_list[start : start + self.batch_size]
                pairs: List[Tuple[str, str]] = [(q_clean, p) for p in batch_passages]
                inputs = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self._torch_device) for k, v in inputs.items()}
                logits = self._model(**inputs, return_dict=True).logits
                if logits.ndim == 2 and logits.shape[-1] == 1:
                    scores = logits.squeeze(-1)
                elif logits.ndim == 2 and logits.shape[-1] >= 2:
                    # Standard 2-class cross-encoder: class 1 logit minus class 0 logit
                    scores = logits[:, -1]
                else:
                    scores = logits.view(-1)
                all_logits.extend(scores.float().cpu().tolist())

        probs = sigmoid_array(np.asarray(all_logits, dtype=np.float64))
        return [float(p) for p in probs]
