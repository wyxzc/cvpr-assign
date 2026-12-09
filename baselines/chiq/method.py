"""Core CHIQ-AD algorithm: Step 1 Contextual History Enhancement -> Step 2 Ad-hoc Rewriting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from baselines.chiq.prompts import (
    HistoryEnhancementResult,
    build_chiq_rewrite_messages,
    build_enhance_messages,
    parse_chiq_rewrite,
    parse_enhancement_output,
)
from baselines.common.runner_utils import format_history_block
from src.llm_client import OpenAICompatClient


@dataclass
class CHIQConfig:
    temperature: float = 0.0
    enhance_max_tokens: int = 220
    rewrite_max_tokens: int = 128
    max_history_messages: int = 6
    disable_thinking: bool = True
    use_demonstrations: bool = True
    skip_turn1: bool = True
    coarse_k: int = 30
    top_k: int = 5


@dataclass
class CHIQOutput:
    query: str
    enhancement: HistoryEnhancementResult
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    skipped_turn1: bool = False


def run_chiq_ad(
    client: OpenAICompatClient,
    task: Dict[str, Any],
    config: CHIQConfig,
) -> CHIQOutput:
    """Execute the two-step CHIQ-AD pipeline for a single conversational turn."""
    current = (task.get("current_query") or "").strip()
    history = task.get("history", [])

    if config.skip_turn1 and not history:
        return CHIQOutput(
            query=current,
            enhancement=HistoryEnhancementResult(
                topic_switch=False,
                enhanced_history="",
                disambiguation="",
                parse_ok=True,
            ),
            skipped_turn1=True,
        )

    # Step 1: Contextual History Enhancement (ITS + IHS + IQD)
    enh_msgs = build_enhance_messages(
        task=task,
        max_history_messages=config.max_history_messages,
        use_demonstrations=config.use_demonstrations,
    )
    enh_resp = client.chat(
        messages=enh_msgs,
        temperature=config.temperature,
        max_tokens=config.enhance_max_tokens,
        disable_thinking=config.disable_thinking,
    )
    fallback_hist = format_history_block(history, max_history_messages=config.max_history_messages)
    enhancement = parse_enhancement_output(enh_resp.content, fallback_history=fallback_hist)

    # Step 2: Ad-hoc Query Rewriting conditioned on Enhanced History (CHIQ-AD)
    rew_msgs = build_chiq_rewrite_messages(task=task, enhancement=enhancement)
    rew_resp = client.chat(
        messages=rew_msgs,
        temperature=config.temperature,
        max_tokens=config.rewrite_max_tokens,
        disable_thinking=config.disable_thinking,
    )
    rewritten = parse_chiq_rewrite(rew_resp.content, fallback_query=current)

    return CHIQOutput(
        query=rewritten,
        enhancement=enhancement,
        model=rew_resp.model or enh_resp.model,
        prompt_tokens=enh_resp.prompt_tokens + rew_resp.prompt_tokens,
        completion_tokens=enh_resp.completion_tokens + rew_resp.completion_tokens,
        total_tokens=enh_resp.total_tokens + rew_resp.total_tokens,
        latency_ms=round(enh_resp.latency_ms + rew_resp.latency_ms, 2),
        skipped_turn1=False,
    )


def retrieve_chiq_for_task(
    query: str,
    retriever: Any,
    reranker: Optional[Any],
    config: CHIQConfig,
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], float, float]:
    """Retrieve Dense-only Top-K and optional Dense(Top-30)+Reranker(Top-K)."""
    t_dense = time.perf_counter()
    fetch_k = max(config.coarse_k, config.top_k) if reranker is not None else config.top_k
    candidates = retriever.retrieve(query, top_k=fetch_k)
    dense_ms = (time.perf_counter() - t_dense) * 1000.0
    dense_top_k = candidates[: config.top_k]

    reranked_top_k: Optional[List[Dict[str, Any]]] = None
    rr_ms = 0.0
    if reranker is not None:
        t_rr = time.perf_counter()
        reranked_top_k = reranker.rerank(
            pos_query=query,
            candidates=candidates,
            top_k=config.top_k,
        )
        rr_ms = (time.perf_counter() - t_rr) * 1000.0

    return dense_top_k, reranked_top_k, dense_ms, rr_ms
