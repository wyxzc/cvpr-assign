"""Core ICR algorithm: Iterative Clarification-Rewriting loop + PRRF retrieval fusion.

Implements:
  - Alternating Clarification -> Rewriting trajectory generation
  - Process-aware Reciprocal Rank Fusion (PRRF, Equation 7 of Cao et al., EMNLP 2025):
        PRRF(d) = sum_{i=1}^{|Q|}  i / (rank(r_i, d) + k),   k = 60
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from baselines.icr.prompts import (
    build_clarification_messages,
    build_rewrite_messages,
    parse_clarification_output,
    parse_rewrite_output,
)
from src.llm_client import OpenAICompatClient


@dataclass
class ICRConfig:
    max_iters: int = 3
    temperature: float = 0.0
    clarify_max_tokens: int = 96
    rewrite_max_tokens: int = 128
    max_history_messages: int = 6
    disable_thinking: bool = True
    use_demonstrations: bool = True
    skip_turn1: bool = True
    prrf_k: int = 60
    pool_k: int = 100
    coarse_k: int = 30
    top_k: int = 5
    fusion: str = "prrf"  # "prrf" | "final_only"


@dataclass
class ICRTrajectoryOutput:
    rewrites: List[str]
    final_query: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "clarifier_stop"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    skipped_turn1: bool = False


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower()).rstrip("?.!")


def run_icr_trajectory(
    client: OpenAICompatClient,
    task: Dict[str, Any],
    config: ICRConfig,
) -> ICRTrajectoryOutput:
    """Execute alternating [Clarification] -> [Rewrite] iterations for one conversational turn."""
    current = (task.get("current_query") or "").strip()
    history = task.get("history", [])

    if config.skip_turn1 and not history:
        return ICRTrajectoryOutput(
            rewrites=[current],
            final_query=current,
            steps=[],
            stop_reason="skipped_turn1",
            skipped_turn1=True,
        )

    working_query = current
    steps: List[Dict[str, Any]] = []
    rewrites: List[str] = []
    seen_clarifications: set[str] = set()
    seen_rewrites: set[str] = {_norm_q(current)}

    p_tok = 0
    c_tok = 0
    t_tok = 0
    total_lat = 0.0
    model_used = ""
    stop_reason = "max_iters"

    for step_idx in range(1, config.max_iters + 1):
        # 1) Clarification step
        clarify_msgs = build_clarification_messages(
            task=task,
            working_query=working_query,
            previous_steps=steps,
            max_history_messages=config.max_history_messages,
            use_demonstrations=config.use_demonstrations,
        )
        c_resp = client.chat(
            messages=clarify_msgs,
            temperature=config.temperature,
            max_tokens=config.clarify_max_tokens,
            disable_thinking=config.disable_thinking,
        )
        p_tok += c_resp.prompt_tokens
        c_tok += c_resp.completion_tokens
        t_tok += c_resp.total_tokens
        total_lat += c_resp.latency_ms
        model_used = c_resp.model

        clarification = parse_clarification_output(c_resp.content)
        if not clarification:
            stop_reason = "clarifier_stop"
            break
        norm_c = _norm_q(clarification)
        if norm_c in seen_clarifications:
            stop_reason = "duplicate_clarification"
            break
        seen_clarifications.add(norm_c)

        # 2) Rewriting step
        rewrite_msgs = build_rewrite_messages(
            task=task,
            working_query=working_query,
            clarification=clarification,
            max_history_messages=config.max_history_messages,
            use_demonstrations=config.use_demonstrations,
        )
        r_resp = client.chat(
            messages=rewrite_msgs,
            temperature=config.temperature,
            max_tokens=config.rewrite_max_tokens,
            disable_thinking=config.disable_thinking,
        )
        p_tok += r_resp.prompt_tokens
        c_tok += r_resp.completion_tokens
        t_tok += r_resp.total_tokens
        total_lat += r_resp.latency_ms
        model_used = r_resp.model

        refined = parse_rewrite_output(r_resp.content, fallback_query=working_query)
        norm_r = _norm_q(refined)
        if not refined or norm_r in seen_rewrites or norm_r == norm_c:
            stop_reason = "converged_rewrite"
            break

        seen_rewrites.add(norm_r)
        working_query = refined
        rewrites.append(refined)
        steps.append(
            {
                "step": step_idx,
                "clarification": clarification,
                "rewrite": refined,
            }
        )

    if not rewrites:
        rewrites = [current]
    final_query = rewrites[-1]

    return ICRTrajectoryOutput(
        rewrites=rewrites,
        final_query=final_query,
        steps=steps,
        stop_reason=stop_reason,
        model=model_used,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        latency_ms=round(total_lat, 2),
        skipped_turn1=False,
    )


def prrf_fuse(
    ranked_lists: Sequence[Sequence[Dict[str, Any]]],
    k: int = 60,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """Process-aware Reciprocal Rank Fusion (PRRF, Eq. 7 of Cao et al., EMNLP 2025).

        PRRF(d) = sum_{i=1}^{|Q|}  i / (rank(r_i, d) + k)

    Higher iteration index `i` (1-based) gives greater weight to later, more refined
    rewritten queries while retaining complementary hits from earlier iterations.
    """
    if not ranked_lists:
        return []

    scores: Dict[str, float] = {}
    best_single: Dict[str, float] = {}
    passage_meta: Dict[str, Dict[str, Any]] = {}

    for iter_idx, plist in enumerate(ranked_lists, start=1):
        weight = float(iter_idx)
        for rank_idx, p in enumerate(plist, start=1):
            pid = p["passage_id"]
            contrib = weight / (float(rank_idx) + float(k))
            scores[pid] = scores.get(pid, 0.0) + contrib
            prev_best = best_single.get(pid, -1e9)
            sc = float(p.get("score", 0.0))
            if sc > prev_best:
                best_single[pid] = sc
            if pid not in passage_meta:
                passage_meta[pid] = dict(p)

    ordered_pids = sorted(
        scores.keys(),
        key=lambda pid: (scores[pid], best_single.get(pid, 0.0), pid),
        reverse=True,
    )

    out: List[Dict[str, Any]] = []
    for new_rank, pid in enumerate(ordered_pids[:top_k], start=1):
        rec = dict(passage_meta[pid])
        rec["score"] = round(float(scores[pid]), 6)
        rec["rank"] = new_rank
        rec["prrf_score"] = round(float(scores[pid]), 6)
        out.append(rec)
    return out


def retrieve_icr_for_task(
    rewrites: Sequence[str],
    fallback_query: str,
    retriever: Any,
    reranker: Optional[Any],
    config: ICRConfig,
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]], float, float]:
    """Run dense retrieval across ICR trajectory queries, fuse via PRRF, and optionally rerank.

    Returns:
      `(final_query, dense_top_k, reranked_top_k_or_None, dense_latency_ms, rerank_latency_ms)`
    """
    cleaned = [q.strip() for q in rewrites if q and q.strip()]
    if not cleaned:
        cleaned = [fallback_query]
    final_query = cleaned[-1]

    t_dense = time.perf_counter()
    fetch_k = max(config.coarse_k, config.top_k) if reranker is not None else config.top_k

    if config.fusion == "final_only" or len(cleaned) == 1:
        candidates = retriever.retrieve(final_query, top_k=fetch_k)
    else:
        pool_k = max(config.pool_k, fetch_k)
        ranked_lists = [retriever.retrieve(rq, top_k=pool_k) for rq in cleaned]
        candidates = prrf_fuse(ranked_lists, k=config.prrf_k, top_k=fetch_k)

    dense_latency_ms = (time.perf_counter() - t_dense) * 1000.0
    dense_top_k = candidates[: config.top_k]

    reranked_top_k: Optional[List[Dict[str, Any]]] = None
    rerank_latency_ms = 0.0
    if reranker is not None:
        t_rr = time.perf_counter()
        reranked_top_k = reranker.rerank(
            pos_query=final_query,
            candidates=candidates,
            top_k=config.top_k,
        )
        rerank_latency_ms = (time.perf_counter() - t_rr) * 1000.0

    return final_query, dense_top_k, reranked_top_k, dense_latency_ms, rerank_latency_ms
