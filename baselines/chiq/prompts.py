"""Prompt templates and parsers for CHIQ-AD (Contextual History Enhancement for Query Rewriting).

Follows the two-step framework from:
  Mo et al., "CHIQ: Contextual History Enhancement for Improving Query Rewriting
  in Conversational Search" (EMNLP 2024, arXiv:2406.05013).

Step 1 (History Enhancement):
  Combines Topic Switch Handling (ITS), History Summarization (IHS), and
  Question/Context Disambiguation (IQD/IRE) to produce a clean, denoised,
  relevant contextual summary before rewriting.

Step 2 (Ad-hoc Query Rewriting, CHIQ-AD):
  Generates the standalone search query conditioned on the enhanced history
  and the current user question.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from baselines.common.runner_utils import CODE_FENCE_RE, format_history_block, strip_thinking

CHIQ_ENHANCE_SYSTEM_PROMPT = (
    "You are a conversational search context enhancer performing Step 1 of CHIQ "
    "(Contextual History Enhancement for Query Rewriting).\n"
    "Given the raw Conversation History and the user's Current Question, clean and enhance "
    "the conversation history BEFORE query rewriting by performing three operations:\n"
    "1. Topic Switch Detection (ITS): Determine whether the Current Question switches to a "
    "completely new, unrelated topic (`topic_switch`: true/false).\n"
    "2. Relevant History Summary (IHS): If `topic_switch` is false, filter out irrelevant or "
    "redundant turns and summarize ONLY the key entities, facts, and context from the history "
    "that are relevant to understanding the Current Question. If `topic_switch` is true, output \"\".\n"
    "3. Reference Disambiguation (IQD): Briefly note how any pronouns, ellipses, or implicit "
    "references in the Current Question map to entities/concepts in the relevant history "
    "(or output \"\" if the Current Question is already self-contained).\n\n"
    "Output ONLY one valid JSON object (no markdown fences, no commentary):\n"
    "{\n"
    '  "topic_switch": false,\n'
    '  "enhanced_history": "concise denoised summary of relevant prior turns",\n'
    '  "disambiguation": "brief mapping of unresolved references (or empty string)"\n'
    "}"
)

CHIQ_ENHANCE_DEMONSTRATIONS: List[Dict[str, str]] = [
    {
        "user": (
            "Conversation History:\n"
            "User: Who painted the Mona Lisa?\n"
            "Assistant: The Mona Lisa was painted by Leonardo da Vinci during the Italian Renaissance.\n"
            "User: Where is it displayed?\n"
            "Assistant: It is displayed at the Louvre Museum in Paris, France.\n\n"
            "Current User Question:\n"
            "When was he born?"
        ),
        "assistant": (
            '{"topic_switch": false, '
            '"enhanced_history": "The conversation discusses the Mona Lisa, painted by Leonardo da Vinci during the Italian Renaissance, currently displayed at the Louvre Museum in Paris.", '
            '"disambiguation": "The pronoun \'he\' refers to Leonardo da Vinci."}'
        ),
    },
    {
        "user": (
            "Conversation History:\n"
            "User: What is the boiling point of ethanol?\n"
            "Assistant: Ethanol boils at 78.37 degrees Celsius at standard atmospheric pressure.\n\n"
            "Current User Question:\n"
            "How do I renew a US passport by mail?"
        ),
        "assistant": (
            '{"topic_switch": true, '
            '"enhanced_history": "", '
            '"disambiguation": ""}'
        ),
    },
]

CHIQ_REWRITE_SYSTEM_PROMPT = (
    "You are an expert conversational search query rewriter performing Step 2 (CHIQ-AD) "
    "using an enhanced, denoised conversation context.\n"
    "Given the Enhanced Relevant History, Reference Disambiguation, and the Current User Question, "
    "rewrite the Current User Question into a single, clear, concise, self-contained standalone search query.\n\n"
    "Rules:\n"
    "1. Use the Enhanced Relevant History and Disambiguation to resolve all pronouns, coreferences, "
    "and ellipses accurately.\n"
    "2. If `Topic Switch` is true or Enhanced Relevant History is empty, keep the Current User Question "
    "clean and independent without injecting old entities.\n"
    "3. Keep the query concise and strictly faithful to the user's intent; do NOT invent unrequested constraints.\n"
    "4. Output ONLY the rewritten search query text, with no explanation, labels, or quotes."
)

_REWRITE_PREFIX_RE = re.compile(
    r"^\s*(?:rewritten\s+query|standalone\s+query|search\s+query|query|rewrite)\s*:\s*",
    flags=re.IGNORECASE,
)


@dataclass
class HistoryEnhancementResult:
    topic_switch: bool
    enhanced_history: str
    disambiguation: str
    parse_ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic_switch": self.topic_switch,
            "enhanced_history": self.enhanced_history,
            "disambiguation": self.disambiguation,
            "parse_ok": self.parse_ok,
        }


def build_enhance_messages(
    task: Dict[str, Any],
    max_history_messages: int = 6,
    use_demonstrations: bool = True,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": CHIQ_ENHANCE_SYSTEM_PROMPT}]
    if use_demonstrations:
        for demo in CHIQ_ENHANCE_DEMONSTRATIONS:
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


def _extract_json(raw_text: str) -> Dict[str, Any] | None:
    text = strip_thinking(raw_text)
    fence = CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def parse_enhancement_output(raw_text: str, fallback_history: str = "") -> HistoryEnhancementResult:
    obj = _extract_json(raw_text)
    if obj is None:
        return HistoryEnhancementResult(
            topic_switch=False,
            enhanced_history=fallback_history,
            disambiguation="",
            parse_ok=False,
        )

    raw_ts = obj.get("topic_switch", False)
    if isinstance(raw_ts, bool):
        ts = raw_ts
    else:
        ts = str(raw_ts).strip().lower() in ("true", "yes", "1")

    enh = " ".join(str(obj.get("enhanced_history") or "").split())
    dis = " ".join(str(obj.get("disambiguation") or "").split())
    if ts:
        enh = ""
        dis = ""
    return HistoryEnhancementResult(
        topic_switch=ts,
        enhanced_history=enh,
        disambiguation=dis,
        parse_ok=True,
    )


def build_chiq_rewrite_messages(
    task: Dict[str, Any],
    enhancement: HistoryEnhancementResult,
) -> List[Dict[str, str]]:
    current = (task.get("current_query") or "").strip()
    enh_text = enhancement.enhanced_history or "(None - independent / topic switch)"
    dis_text = enhancement.disambiguation or "(None)"
    user_content = (
        f"Topic Switch: {'Yes' if enhancement.topic_switch else 'No'}\n\n"
        f"Enhanced Relevant History:\n{enh_text}\n\n"
        f"Reference Disambiguation:\n{dis_text}\n\n"
        f"Current User Question:\n{current}\n\n"
        "Rewritten Standalone Query:"
    )
    return [
        {"role": "system", "content": CHIQ_REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_chiq_rewrite(raw_text: str, fallback_query: str) -> str:
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return fallback_query
    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    val = _REWRITE_PREFIX_RE.sub("", first_line).strip().strip('"').strip("'")
    return " ".join(val.split()) if val else fallback_query
