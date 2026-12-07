"""Core retrieval, generation lexical, and efficiency metric implementations."""

from __future__ import annotations

import collections
import math
import re
import string
from typing import Dict, Iterable, List, Sequence

import numpy as np

PUNCT_TABLE = str.maketrans("", "", string.punctuation)
ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_text(text: str) -> str:
    text = (text or "").lower().translate(PUNCT_TABLE)
    text = ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def tokenize_norm(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


# ---------------------- Retrieval Metrics ---------------------- #


def deduplicate_ordered(ids: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in ids:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    rel_set = {doc_id for doc_id, score in rel_map.items() if score > 0}
    if not rel_set:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in rel_set)
    return hits / len(rel_set)


def hit_at_k(retrieved_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    rel_set = {doc_id for doc_id, score in rel_map.items() if score > 0}
    if not rel_set:
        return 0.0
    return 1.0 if any(doc_id in rel_set for doc_id in retrieved_ids[:k]) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if rel_map.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = rel_map.get(doc_id, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted((r for r in rel_map.values() if r > 0), reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


# ---------------------- Generation Lexical Metrics ---------------------- #


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = tokenize_norm(prediction)
    ref_toks = tokenize_norm(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = collections.Counter(pred_toks) & collections.Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return 2.0 * precision * recall / (precision + recall)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    # Space-optimized DP O(min(len(a), len(b)))
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_toks = tokenize_norm(prediction)
    ref_toks = tokenize_norm(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    lcs = _lcs_length(pred_toks, ref_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_toks)
    rec = lcs / len(ref_toks)
    return 2.0 * prec * rec / (prec + rec)


def best_lexical_scores(prediction: str, gold_answers: Sequence[str]) -> Dict[str, float]:
    if not gold_answers:
        return {"f1": 0.0, "rouge_l": 0.0, "exact_match": 0.0}
    pred_norm = normalize_text(prediction)
    best_f1 = max(token_f1(prediction, g) for g in gold_answers)
    best_rl = max(rouge_l_f1(prediction, g) for g in gold_answers)
    best_em = max(1.0 if pred_norm == normalize_text(g) else 0.0 for g in gold_answers)
    return {"f1": best_f1, "rouge_l": best_rl, "exact_match": best_em}


# ---------------------- Efficiency / Distribution Helpers ---------------------- #


def summarize_numbers(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }
