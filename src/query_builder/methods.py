"""Built-in Query Builder implementations (Captain baseline + starter templates)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.llm_client import OpenAICompatClient
from src.query_builder.base import BaseQueryBuilder
from src.schemas import QueryRecord

DEFAULT_REWRITE_SYSTEM_PROMPT = (
    "You are a search query rewriting assistant for a multi-turn conversational RAG system.\n"
    "Given the conversation history and the user's latest question, rewrite the latest question "
    "into a single, self-contained, unambiguous search query.\n"
    "Rules:\n"
    "1. Resolve pronouns, coreferences, and ellipses using the conversation history.\n"
    "2. If the latest question shifts to a completely new topic, DO NOT inject irrelevant terms "
    "from the old topic.\n"
    "3. Keep the rewritten query concise and faithful to the user's intent.\n"
    "4. Output ONLY the rewritten query text, with no explanation or quotes."
)


class CurrentTurnQueryBuilder(BaseQueryBuilder):
    """Baseline 0: Use ONLY the current user utterance as the search query."""

    name = "current_turn"

    def build(self, task: Dict[str, Any]) -> QueryRecord:
        t0 = time.perf_counter()
        query = (task.get("current_query") or "").strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return QueryRecord(
            task_id=task["task_id"],
            domain=task["domain"],
            query=query,
            method=self.name,
            latency_ms=round(latency_ms, 4),
        )


class HistoryConcatQueryBuilder(BaseQueryBuilder):
    """Baseline 1: Naively concatenate recent conversation history with the current query."""

    name = "history_concat"

    def __init__(self, max_history_turns: int = 4, user_only: bool = True) -> None:
        self.max_history_turns = max_history_turns
        self.user_only = user_only

    def build(self, task: Dict[str, Any]) -> QueryRecord:
        t0 = time.perf_counter()
        history: List[Dict[str, str]] = task.get("history", [])
        if self.user_only:
            turns = [h["text"].strip() for h in history if h.get("role") == "user" and h.get("text")]
        else:
            turns = [
                f"{h.get('role', 'user')}: {h['text'].strip()}"
                for h in history
                if h.get("text")
            ]
        if self.max_history_turns > 0:
            turns = turns[-self.max_history_turns :]
        current = (task.get("current_query") or "").strip()
        parts = turns + [current]
        query = " ".join(p for p in parts if p)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return QueryRecord(
            task_id=task["task_id"],
            domain=task["domain"],
            query=query,
            method=self.name,
            latency_ms=round(latency_ms, 4),
            extra={"max_history_turns": self.max_history_turns, "user_only": self.user_only},
        )


class LLMRewriteQueryBuilder(BaseQueryBuilder):
    """Baseline 2 (Starter template for Member B): Rewrite query via an OpenAI-compatible LLM."""

    name = "llm_rewrite"

    def __init__(
        self,
        client: OpenAICompatClient,
        system_prompt: str = DEFAULT_REWRITE_SYSTEM_PROMPT,
        max_history_messages: int = 6,
        skip_turn1: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 128,
    ) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.max_history_messages = max_history_messages
        self.skip_turn1 = skip_turn1
        self.temperature = temperature
        self.max_tokens = max_tokens

    def build(self, task: Dict[str, Any]) -> QueryRecord:
        history: List[Dict[str, str]] = task.get("history", [])
        current = (task.get("current_query") or "").strip()

        if self.skip_turn1 and not history:
            return QueryRecord(
                task_id=task["task_id"],
                domain=task["domain"],
                query=current,
                method=self.name,
                latency_ms=0.0,
                extra={"skipped_turn1": True},
            )

        recent = history[-self.max_history_messages :] if self.max_history_messages > 0 else history
        hist_lines = []
        for turn in recent:
            role = "User" if turn.get("role") == "user" else "Assistant"
            hist_lines.append(f"{role}: {turn.get('text', '').strip()}")
        hist_block = "\n".join(hist_lines) if hist_lines else "(None)"

        user_prompt = (
            f"Conversation History:\n{hist_block}\n\n"
            f"Latest User Question:\n{current}\n\n"
            "Rewritten Standalone Query:"
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        resp = self.client.chat(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        rewritten = resp.content.strip().strip('"').strip("'")
        if not rewritten:
            rewritten = current

        return QueryRecord(
            task_id=task["task_id"],
            domain=task["domain"],
            query=rewritten,
            method=self.name,
            latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            extra={"model": resp.model, "raw_query": current},
        )


class OfficialRewriteQueryBuilder(BaseQueryBuilder):
    """Reference Oracle: Use MTRAG's official benchmark rewrite (fallback to current_query)."""

    name = "official_rewrite"

    def build(self, task: Dict[str, Any]) -> QueryRecord:
        t0 = time.perf_counter()
        official = (task.get("metadata", {}).get("official_rewrite") or "").strip()
        query = official if official else (task.get("current_query") or "").strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return QueryRecord(
            task_id=task["task_id"],
            domain=task["domain"],
            query=query,
            method=self.name,
            latency_ms=round(latency_ms, 4),
        )


def create_query_builder(
    method: str,
    provider: str = "deepseek",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_history_turns: int = 4,
    user_only: bool = True,
) -> BaseQueryBuilder:
    if method == "current_turn":
        return CurrentTurnQueryBuilder()
    if method == "history_concat":
        return HistoryConcatQueryBuilder(
            max_history_turns=max_history_turns, user_only=user_only
        )
    if method == "official_rewrite":
        return OfficialRewriteQueryBuilder()
    if method == "llm_rewrite":
        client = OpenAICompatClient(provider=provider, model=model, base_url=base_url)
        return LLMRewriteQueryBuilder(client=client)
    raise ValueError(
        f"Unknown query builder method='{method}'. "
        "Available: current_turn, history_concat, official_rewrite, llm_rewrite."
    )
