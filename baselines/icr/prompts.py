"""Prompt templates and parsers for ICR (Iterative Clarification and Rewriting).

Follows the alternating [Clarification] -> [Rewrite] paradigm from:
  Cao et al., "ICR: Iterative Clarification and Rewriting for Conversational Search"
  (EMNLP 2025, arXiv:2509.05100).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from baselines.common.runner_utils import format_history_block, strip_thinking

ICR_CLARIFY_SYSTEM_PROMPT = (
    "You are an expert conversational search analyst performing Iterative Clarification and Rewriting (ICR).\n"
    "Given the conversation history, the original user question, any previous clarification-rewriting steps, "
    "and the Current Working Query, inspect whether the Current Working Query still contains any ambiguity, "
    "unresolved pronoun, coreference, ellipsis, missing subject/entity, or missing contextual constraint "
    "that should be resolved from the Conversation History.\n\n"
    "Rules:\n"
    "1. If the Current Working Query is ALREADY completely self-contained, unambiguous, and faithful to the "
    "user's intent (including when the user switched to a clear new topic), output EXACTLY:\n"
    "[Stop]\n"
    "2. Otherwise, focus on ONLY ONE single most important remaining ambiguity or missing piece of context "
    "that can be resolved from the Conversation History, and output ONE concise clarification question:\n"
    "[Clarification]: <single targeted clarification question about the unresolved term/reference>\n"
    "3. Do NOT ask open-ended preference questions to the user (e.g. 'Are you asking about X or Y?') if the "
    "query is already clear, and do NOT invent unrequested constraints.\n"
    "4. Output ONLY `[Stop]` or `[Clarification]: ...` with no extra explanation."
)

ICR_CLARIFY_DEMONSTRATIONS: List[Dict[str, str]] = [
    {
        "user": (
            "Conversation History:\n"
            "User: Tell me about the Apollo 11 mission.\n"
            "Assistant: Apollo 11 was the 1969 NASA spaceflight that first landed humans, Neil Armstrong and Buzz Aldrin, on the Moon.\n\n"
            "Original User Question:\n"
            "How long did they stay there?\n\n"
            "Previous Steps:\n"
            "(None)\n\n"
            "Current Working Query:\n"
            "How long did they stay there?"
        ),
        "assistant": "[Clarification]: Who does 'they' refer to in the query?",
    },
    {
        "user": (
            "Conversation History:\n"
            "User: Tell me about the Apollo 11 mission.\n"
            "Assistant: Apollo 11 was the 1969 NASA spaceflight that first landed humans, Neil Armstrong and Buzz Aldrin, on the Moon.\n\n"
            "Original User Question:\n"
            "How long did they stay there?\n\n"
            "Previous Steps:\n"
            "Step 1:\n"
            "[Clarification]: Who does 'they' refer to in the query?\n"
            "[Rewrite]: How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay there?\n\n"
            "Current Working Query:\n"
            "How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay there?"
        ),
        "assistant": "[Clarification]: What location does 'there' refer to?",
    },
    {
        "user": (
            "Conversation History:\n"
            "User: Tell me about the Apollo 11 mission.\n"
            "Assistant: Apollo 11 was the 1969 NASA spaceflight that first landed humans, Neil Armstrong and Buzz Aldrin, on the Moon.\n\n"
            "Original User Question:\n"
            "How long did they stay there?\n\n"
            "Previous Steps:\n"
            "Step 1:\n"
            "[Clarification]: Who does 'they' refer to in the query?\n"
            "[Rewrite]: How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay there?\n"
            "Step 2:\n"
            "[Clarification]: What location does 'there' refer to?\n"
            "[Rewrite]: How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay on the Moon?\n\n"
            "Current Working Query:\n"
            "How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay on the Moon?"
        ),
        "assistant": "[Stop]",
    },
]

ICR_REWRITE_SYSTEM_PROMPT = (
    "You are an expert conversational search query rewriter performing the rewriting step of ICR "
    "(Iterative Clarification and Rewriting).\n"
    "Given the conversation history, the original user question, the Current Working Query, and a targeted "
    "Clarification Question, resolve ONLY the ambiguity asked in the Clarification Question using the "
    "conversation history, and produce a progressively refined standalone search query.\n\n"
    "Rules:\n"
    "1. Use facts/entities strictly grounded in the Conversation History to resolve the Clarification Question.\n"
    "2. Keep the rewritten query concise, natural, and strictly faithful to the user's information need.\n"
    "3. NEVER output a clarification question addressed to the user (e.g., never write 'Are you referring to...' "
    "or 'Do you mean...'); ALWAYS output a search query expressing what the user wants to know.\n"
    "4. Do NOT add unrequested constraints or unrelated entities.\n"
    "5. Output ONLY one line in the exact format:\n"
    "[Rewrite]: <refined search query>"
)

ICR_REWRITE_DEMONSTRATIONS: List[Dict[str, str]] = [
    {
        "user": (
            "Conversation History:\n"
            "User: Tell me about the Apollo 11 mission.\n"
            "Assistant: Apollo 11 was the 1969 NASA spaceflight that first landed humans, Neil Armstrong and Buzz Aldrin, on the Moon.\n\n"
            "Original User Question:\n"
            "How long did they stay there?\n\n"
            "Current Working Query:\n"
            "How long did they stay there?\n\n"
            "Clarification Question:\n"
            "Who does 'they' refer to in the query?"
        ),
        "assistant": "[Rewrite]: How long did the Apollo 11 astronauts Neil Armstrong and Buzz Aldrin stay there?",
    },
    {
        "user": (
            "Conversation History:\n"
            "User: How many moons does Jupiter have?\n"
            "Assistant: Jupiter has 95 officially recognized moons.\n\n"
            "Original User Question:\n"
            "I meant Mars specifically, thanks.\n\n"
            "Current Working Query:\n"
            "I meant Mars specifically, thanks.\n\n"
            "Clarification Question:\n"
            "What previous question is the user applying to Mars?"
        ),
        "assistant": "[Rewrite]: How many moons does Mars have?",
    },
]

_STOP_RE = re.compile(
    r"(?:\[\s*stop\s*\]|^\s*stop\s*$|no\s+(?:further\s+)?clarification\s+(?:is\s+)?needed|already\s+(?:clear|self-contained|unambiguous))",
    flags=re.IGNORECASE,
)
_CLARIFY_TAG_RE = re.compile(
    r"^\s*(?:\[\s*clarification\s*\]|clarification(?:\s+question)?)\s*:?\s*",
    flags=re.IGNORECASE,
)
_REWRITE_TAG_RE = re.compile(
    r"^\s*(?:\[\s*rewrite\s*\]|rewritten\s+query|rewrite|query)\s*:?\s*",
    flags=re.IGNORECASE,
)


def _format_previous_steps(steps: Sequence[Dict[str, Any]]) -> str:
    if not steps:
        return "(None)"
    blocks: List[str] = []
    for idx, st in enumerate(steps, start=1):
        blocks.append(
            f"Step {idx}:\n"
            f"[Clarification]: {st.get('clarification', '')}\n"
            f"[Rewrite]: {st.get('rewrite', '')}"
        )
    return "\n".join(blocks)


def build_clarification_messages(
    task: Dict[str, Any],
    working_query: str,
    previous_steps: Sequence[Dict[str, Any]],
    max_history_messages: int = 6,
    use_demonstrations: bool = True,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": ICR_CLARIFY_SYSTEM_PROMPT}]
    if use_demonstrations:
        for demo in ICR_CLARIFY_DEMONSTRATIONS:
            messages.append({"role": "user", "content": demo["user"]})
            messages.append({"role": "assistant", "content": demo["assistant"]})

    hist_block = format_history_block(
        task.get("history", []),
        max_history_messages=max_history_messages,
    )
    original = (task.get("current_query") or "").strip()
    prev_block = _format_previous_steps(previous_steps)
    user_content = (
        f"Conversation History:\n{hist_block}\n\n"
        f"Original User Question:\n{original}\n\n"
        f"Previous Steps:\n{prev_block}\n\n"
        f"Current Working Query:\n{working_query}"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def build_rewrite_messages(
    task: Dict[str, Any],
    working_query: str,
    clarification: str,
    max_history_messages: int = 6,
    use_demonstrations: bool = True,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": ICR_REWRITE_SYSTEM_PROMPT}]
    if use_demonstrations:
        for demo in ICR_REWRITE_DEMONSTRATIONS:
            messages.append({"role": "user", "content": demo["user"]})
            messages.append({"role": "assistant", "content": demo["assistant"]})

    hist_block = format_history_block(
        task.get("history", []),
        max_history_messages=max_history_messages,
    )
    original = (task.get("current_query") or "").strip()
    user_content = (
        f"Conversation History:\n{hist_block}\n\n"
        f"Original User Question:\n{original}\n\n"
        f"Current Working Query:\n{working_query}\n\n"
        f"Clarification Question:\n{clarification}"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def parse_clarification_output(raw_text: str) -> Optional[str]:
    """Parse Clarifier output. Returns `None` if `[Stop]` / no clarification needed, else question text."""
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return None
    # Take first non-empty line
    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    if not first_line:
        return None
    if _STOP_RE.search(first_line):
        return None
    question = _CLARIFY_TAG_RE.sub("", first_line).strip().strip('"').strip("'")
    if not question or _STOP_RE.search(question) or question.lower() in ("none", "n/a", "null"):
        return None
    return " ".join(question.split())


def parse_rewrite_output(raw_text: str, fallback_query: str) -> str:
    """Parse Rewriter output `[Rewrite]: ...` with safe fallback."""
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return fallback_query
    # Prefer line containing [Rewrite]
    for ln in cleaned.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^(?:\[\s*rewrite\s*\]|rewritten\s+query|rewrite)\s*:?", s, flags=re.IGNORECASE):
            val = _REWRITE_TAG_RE.sub("", s).strip().strip('"').strip("'")
            if val:
                return " ".join(val.split())
    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    val = _REWRITE_TAG_RE.sub("", first_line).strip().strip('"').strip("'")
    return " ".join(val.split()) if val else fallback_query
