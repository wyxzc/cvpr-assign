"""Core LLM4CS-RAR algorithm: multi-sample CoT+RAR generation & vector aggregation.

Implements Section 3.2 (RAR prompting) and Section 3.3 (MaxProb / SC / Mean content
aggregation) of Mao et al. (EMNLP 2023 Findings, arXiv:2303.06573).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from baselines.llm4cs_rar.prompts import (
    RARSamplesParseResult,
    build_rar_messages,
    parse_rar_completion,
)
from src.llm_client import OpenAICompatClient, estimate_tokens


@dataclass
class LLM4CSRARConfig:
    n_samples: int = 5
    temperature: float = 0.7
    max_tokens: int = 384
    max_history_messages: int = 6
    disable_thinking: bool = True
    use_demonstrations: bool = True
    skip_turn1: bool = False
    aggregation: str = "mean"  # "mean" | "maxprob" | "sc"
    response_weight: float = 0.5  # Equal weight 0.5*e(q) + 0.5*e(r) per LLM4CS Eq. (3.3)
    response_as_query: bool = False  # False = encode hypothetical passage without BGE query prefix
    coarse_k: int = 30
    top_k: int = 5


@dataclass
class RARGenerationOutput:
    samples: List[RARSamplesParseResult]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


def _call_chat_multi(
    client: OpenAICompatClient,
    messages: List[Dict[str, str]],
    n_samples: int,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
) -> Tuple[List[str], str, int, int, int, float]:
    """Request `n_samples` completions in a single OpenAI/vLLM call (with sequential fallback)."""
    t0 = time.perf_counter()
    eff_temp = temperature if n_samples > 1 else 0.0
    extra_body: Optional[Dict[str, Any]] = None
    if disable_thinking:
        if client.provider == "deepseek":
            extra_body = {"thinking": {"type": "disabled"}}
        else:
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    # Attempt batched `n=n_samples` first (natively supported by vLLM & OpenAI)
    last_err: Optional[Exception] = None
    for attempt in range(1, client.max_retries + 1):
        try:
            kwargs: Dict[str, Any] = {
                "model": client.model,
                "messages": messages,
                "temperature": eff_temp,
                "max_tokens": max_tokens,
                "n": n_samples,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            resp = client._client.chat.completions.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            contents = [(c.message.content or "").strip() for c in resp.choices]
            usage = getattr(resp, "usage", None)
            if usage is not None:
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
            else:
                p_tok = estimate_tokens("\n".join(m.get("content", "") for m in messages))
                c_tok = sum(estimate_tokens(x) for x in contents)
                t_tok = p_tok + c_tok
            model_name = getattr(resp, "model", None) or client.model
            return contents, model_name, p_tok, c_tok, t_tok, round(latency_ms, 2)
        except Exception as exc:
            last_err = exc
            # If backend rejects n>1, fall back to sequential chat calls
            if n_samples > 1 and ("n" in str(exc).lower() or "choices" in str(exc).lower()):
                break
            if attempt < client.max_retries:
                time.sleep(min(2.0 * attempt, 6.0))

    # Sequential fallback
    contents_fb: List[str] = []
    p_sum = 0
    c_sum = 0
    t_sum = 0
    model_used = client.model
    t0_fb = time.perf_counter()
    for _ in range(n_samples):
        r = client.chat(
            messages=messages,
            temperature=eff_temp,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
        )
        contents_fb.append(r.content)
        p_sum += r.prompt_tokens
        c_sum += r.completion_tokens
        t_sum += r.total_tokens
        model_used = r.model
    lat_fb = round((time.perf_counter() - t0_fb) * 1000.0, 2)
    if not contents_fb and last_err is not None:
        raise RuntimeError(f"LLM4CS-RAR generation failed: {last_err}") from last_err
    return contents_fb, model_used, p_sum, c_sum, t_sum, lat_fb


def generate_rar_samples(
    client: OpenAICompatClient,
    task: Dict[str, Any],
    config: LLM4CSRARConfig,
) -> RARGenerationOutput:
    """Generate `N` CoT+RAR (rewrite, hypothetical response) samples for a single task."""
    current = (task.get("current_query") or "").strip()
    history = task.get("history", [])
    if config.skip_turn1 and not history:
        return RARGenerationOutput(
            samples=[
                RARSamplesParseResult(
                    thought="",
                    rewrite=current,
                    response="",
                    parse_ok=True,
                )
            ],
            model="",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=0.0,
        )

    messages = build_rar_messages(
        task=task,
        max_history_messages=config.max_history_messages,
        use_demonstrations=config.use_demonstrations,
    )
    raw_list, model_name, p_tok, c_tok, t_tok, lat_ms = _call_chat_multi(
        client=client,
        messages=messages,
        n_samples=config.n_samples,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        disable_thinking=config.disable_thinking,
    )
    parsed = [parse_rar_completion(raw, fallback_query=current) for raw in raw_list]
    if not parsed:
        parsed = [RARSamplesParseResult(thought="", rewrite=current, response="", parse_ok=False)]
    return RARGenerationOutput(
        samples=parsed,
        model=model_name,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        latency_ms=lat_ms,
    )


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        return (v / norm).astype(np.float32)
    return v.astype(np.float32)


def aggregate_rar_vectors(
    rewrite_embs: np.ndarray,
    response_embs: Optional[np.ndarray],
    has_response: Sequence[bool],
    aggregation: str = "mean",
    response_weight: float = 0.5,
) -> Tuple[np.ndarray, int]:
    """Aggregate N `(rewrite, response)` embeddings into a single L2-normalized intent vector.

    Implements LLM4CS Section 3.3:
      - Per-sample pair vector: v_i = (1 - w) * e(q_i) + w * e(r_i)  (default w = 0.5)
      - `maxprob`: s = norm(v_0)
      - `mean`:    s = norm((1/N) * sum_i v_i)
      - `sc`:      s = norm(v_{k*}) where k* maximizes sum_j cos(v_k, v_j)

    Returns `(intent_vector, consensus_index)` where `consensus_index` identifies the
    rewrite most aligned with the aggregated intent vector (used as text query for
    Cross-Encoder reranking and reporting).
    """
    n = rewrite_embs.shape[0]
    if n == 0:
        raise ValueError("Cannot aggregate zero embeddings.")

    w = float(response_weight)
    pair_vecs: List[np.ndarray] = []
    for i in range(n):
        q_v = _l2_normalize(rewrite_embs[i])
        if response_embs is not None and i < len(has_response) and has_response[i]:
            r_v = _l2_normalize(response_embs[i])
            v_i = (1.0 - w) * q_v + w * r_v
        else:
            v_i = q_v
        pair_vecs.append(v_i.astype(np.float32))

    mat = np.vstack(pair_vecs)  # (N, dim)
    normed_mat = np.vstack([_l2_normalize(v) for v in pair_vecs])

    agg = aggregation.strip().lower()
    if agg == "maxprob":
        intent = _l2_normalize(mat[0])
        return intent, 0

    if agg == "sc":
        sim_matrix = normed_mat @ normed_mat.T
        best_idx = int(np.argmax(sim_matrix.sum(axis=1)))
        return normed_mat[best_idx], best_idx

    if agg == "mean":
        mean_vec = _l2_normalize(np.mean(mat, axis=0))
        # Consensus rewrite: rewrite whose normalized embedding is closest to mean intent
        normed_q = np.vstack([_l2_normalize(rewrite_embs[i]) for i in range(n)])
        sims_to_mean = normed_q @ mean_vec
        consensus_idx = int(np.argmax(sims_to_mean))
        return mean_vec, consensus_idx

    raise ValueError(f"Unknown aggregation='{aggregation}'. Choose 'mean', 'maxprob', or 'sc'.")


def retrieve_rar_for_task(
    samples: Sequence[Dict[str, Any]],
    fallback_query: str,
    retriever: Any,
    reranker: Optional[Any],
    config: LLM4CSRARConfig,
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]], float, float]:
    """Encode RAR samples, aggregate intent vector, run FAISS dense retrieval, and optionally rerank.

    Returns:
      `(consensus_rewrite, dense_top_k, reranked_top_k_or_None, dense_latency_ms, rerank_latency_ms)`
    """
    rewrites: List[str] = []
    responses: List[str] = []
    has_resp: List[bool] = []
    for s in samples:
        rq = (s.get("rewrite") or "").strip() or fallback_query
        rs = (s.get("response") or "").strip()
        rewrites.append(rq)
        responses.append(rs if rs else rq)
        has_resp.append(bool(rs))
    if not rewrites:
        rewrites = [fallback_query]
        responses = [fallback_query]
        has_resp = [False]

    t_dense = time.perf_counter()
    q_embs = retriever.encode_texts(rewrites, is_query=True)
    if any(has_resp):
        r_embs = retriever.encode_texts(responses, is_query=config.response_as_query)
    else:
        r_embs = None

    intent_vec, consensus_idx = aggregate_rar_vectors(
        rewrite_embs=q_embs,
        response_embs=r_embs,
        has_response=has_resp,
        aggregation=config.aggregation,
        response_weight=config.response_weight,
    )
    consensus_rewrite = rewrites[consensus_idx]

    fetch_k = max(config.coarse_k, config.top_k) if reranker is not None else config.top_k
    candidates = retriever.search_by_vector(intent_vec, top_k=fetch_k)
    dense_latency_ms = (time.perf_counter() - t_dense) * 1000.0
    dense_top_k = candidates[: config.top_k]

    reranked_top_k: Optional[List[Dict[str, Any]]] = None
    rerank_latency_ms = 0.0
    if reranker is not None:
        t_rr = time.perf_counter()
        reranked_top_k = reranker.rerank(
            pos_query=consensus_rewrite,
            candidates=candidates,
            top_k=config.top_k,
        )
        rerank_latency_ms = (time.perf_counter() - t_rr) * 1000.0

    return consensus_rewrite, dense_top_k, reranked_top_k, dense_latency_ms, rerank_latency_ms
