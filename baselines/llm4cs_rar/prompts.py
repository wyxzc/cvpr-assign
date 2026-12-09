"""Prompt templates and output parsers for LLM4CS-RAR (CoT + Rewriting-And-Response).

Follows the [Instruction, Demonstrations, Input] structure from:
  Mao et al., "Large Language Models Know Your Contextual Search Intent:
  A Prompting Framework for Conversational Search" (EMNLP 2023 Findings, arXiv:2303.06573).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from baselines.common.runner_utils import CODE_FENCE_RE, format_history_block, strip_thinking

LLM4CS_RAR_SYSTEM_PROMPT = (
    "You are an expert conversational search intent interpreter.\n"
    "Given a multi-turn conversation history and the user's current question, "
    "your task is to jointly understand the user's contextual search intent by:\n"
    "1. Thinking step-by-step (`Thought`) to resolve pronouns, coreferences, ellipses, "
    "and topic shifts from the conversation history.\n"
    "2. Writing a clear, concise, self-contained standalone search query (`Rewrite`) "
    "that accurately captures the user's contextual search intent.\n"
    "3. Writing a concise, informative hypothetical reference passage (`Response`, 2-4 sentences) "
    "that directly answers the rewritten search query with relevant factual terminology.\n\n"
    "Rules:\n"
    "- If the current question switches to a new topic or is already self-contained, "
    "do NOT inject unrelated entities from previous turns.\n"
    "- Always follow the exact three-line output format:\n"
    "Thought: <brief reasoning>\n"
    "Rewrite: <standalone search query>\n"
    "Response: <concise hypothetical passage answering the query>"
)

# Domain-neutral in-context demonstrations following LLM4CS Appendix A ([Instruction, Demonstrations, Input]).
LLM4CS_RAR_DEMONSTRATIONS: List[Dict[str, str]] = [
    {
        "user": (
            "Conversation History:\n"
            "User: What is the capital of Australia?\n"
            "Assistant: The capital of Australia is Canberra, chosen in 1908 as a compromise "
            "between Sydney and Melbourne.\n\n"
            "Current User Question:\n"
            "How many people live there?"
        ),
        "assistant": (
            "Thought: The pronoun 'there' refers to Canberra, the capital of Australia discussed in the previous turn. "
            "The user wants to know the population of Canberra.\n"
            "Rewrite: What is the population of Canberra, Australia?\n"
            "Response: Canberra is the capital city of Australia and is located within the Australian Capital Territory. "
            "With a population of over 450,000 residents, Canberra is Australia's largest inland city and eighth-largest city overall."
        ),
    },
    {
        "user": (
            "Conversation History:\n"
            "User: When was the James Webb Space Telescope launched?\n"
            "Assistant: The James Webb Space Telescope was launched on December 25, 2021.\n\n"
            "Current User Question:\n"
            "Speaking of unrelated things, how does photosynthesis work in plants?"
        ),
        "assistant": (
            "Thought: The user explicitly shifts to a completely new, self-contained topic about photosynthesis in plants, "
            "so no terms from the James Webb Space Telescope should be carried over.\n"
            "Rewrite: How does photosynthesis work in plants?\n"
            "Response: Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert "
            "light energy into chemical energy. Using chlorophyll inside chloroplasts, plants absorb sunlight to transform "
            "water and carbon dioxide into glucose and release oxygen as a byproduct."
        ),
    },
]

_FIELD_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*|##\s*)?(Thought|Reasoning|Rewrite|Rewritten Query|Query|Response|Answer|Passage)(?:\*\*)?\s*:\s*(?:\*\*)?\s*",
    flags=re.IGNORECASE,
)


@dataclass
class RARSamplesParseResult:
    thought: str
    rewrite: str
    response: str
    parse_ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thought": self.thought,
            "rewrite": self.rewrite,
            "response": self.response,
            "parse_ok": self.parse_ok,
        }


def build_rar_messages(
    task: Dict[str, Any],
    max_history_messages: int = 6,
    use_demonstrations: bool = True,
) -> List[Dict[str, str]]:
    """Construct chat messages for CoT + RAR prompting."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": LLM4CS_RAR_SYSTEM_PROMPT}]
    if use_demonstrations:
        for demo in LLM4CS_RAR_DEMONSTRATIONS:
            messages.append({"role": "user", "content": demo["user"]})
            messages.append({"role": "assistant", "content": demo["assistant"]})

    hist_block = format_history_block(
        task.get("history", []),
        max_history_messages=max_history_messages,
    )
    current = (task.get("current_query") or "").strip()
    user_content = (
        f"Conversation History:\n{hist_block}\n\n"
        f"Current User Question:\n{current}"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def _clean_text(text: str) -> str:
    return " ".join((text or "").strip().strip('"').strip("'").split())


def parse_rar_completion(raw_text: str, fallback_query: str) -> RARSamplesParseResult:
    """Parse Thought / Rewrite / Response from a single RAR generation."""
    cleaned = strip_thinking(raw_text)
    fence = CODE_FENCE_RE.search(cleaned)
    if fence:
        inner = fence.group(1).strip()
        if inner.startswith("{"):
            cleaned = inner

    # Optional JSON fallback if the model ever returns JSON
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                thought = _clean_text(str(obj.get("thought") or obj.get("Thought") or ""))
                rewrite = _clean_text(
                    str(obj.get("rewrite") or obj.get("Rewrite") or obj.get("query") or "")
                )
                response = _clean_text(
                    str(obj.get("response") or obj.get("Response") or obj.get("passage") or "")
                )
                if rewrite or response:
                    return RARSamplesParseResult(
                        thought=thought,
                        rewrite=rewrite or fallback_query,
                        response=response,
                        parse_ok=bool(rewrite and response),
                    )
        except Exception:
            pass

    matches = list(_FIELD_RE.finditer(cleaned))
    if matches:
        thought = ""
        rewrite = ""
        response = ""
        for idx, m in enumerate(matches):
            key = m.group(1).strip().lower()
            val_start = m.end()
            val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            val = _clean_text(cleaned[val_start:val_end])
            if key in ("thought", "reasoning") and not thought:
                thought = val
            elif key in ("rewrite", "rewritten query", "query") and not rewrite:
                rewrite = val
            elif key in ("response", "answer", "passage") and not response:
                response = val
        if rewrite or response:
            return RARSamplesParseResult(
                thought=thought,
                rewrite=rewrite or fallback_query,
                response=response,
                parse_ok=bool(rewrite and response),
            )

    # Graceful fallback: treat first short line as rewrite if possible
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) >= 2:
        return RARSamplesParseResult(
            thought="",
            rewrite=_clean_text(lines[0]) or fallback_query,
            response=_clean_text(" ".join(lines[1:])),
            parse_ok=False,
        )
    return RARSamplesParseResult(
        thought="",
        rewrite=_clean_text(cleaned) if cleaned else fallback_query,
        response="",
        parse_ok=False,
    )
