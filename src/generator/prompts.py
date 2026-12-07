"""Frozen RAG System Prompt and context construction helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

RAG_SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant for a multi-turn question answering system.\n"
    "Answer the user's latest question strictly based on the provided Reference Passages "
    "and the Conversation History.\n"
    "Strict Guidelines:\n"
    "1. Ground every factual claim in the Reference Passages. Do NOT rely on outside parametric "
    "knowledge or fabricate information.\n"
    "2. Use the Conversation History to understand coreferences, ellipses, and follow-up intent.\n"
    "3. If the Reference Passages do not contain enough information to answer the question, "
    "explicitly state that the provided documents do not contain the answer.\n"
    "4. Keep the response concise, clear, and directly responsive to the user's question."
)


def format_passages(
    passages: List[Dict[str, Any]],
    max_passages: int = 5,
    max_passage_chars: int = 2000,
    max_total_context_chars: int = 0,
) -> Tuple[str, List[str]]:
    """
    Format retrieved passages into a clean numbered context block.such as:
    ```text
    Reference Passages:
    [Passage 1] 标题
    段落正文...

    [Passage 2] 标题
    段落正文...

    User Question:
    当前问题
    ```
    """
    selected = passages[:max_passages] if max_passages > 0 else passages
    blocks: List[str] = []
    used_ids: List[str] = []
    total_chars = 0

    for idx, p in enumerate(selected, start=1):
        title = (p.get("title") or "").strip()
        text = (p.get("text") or "").strip()
        if max_passage_chars > 0 and len(text) > max_passage_chars:
            text = text[:max_passage_chars].rstrip() + "..."
        header = f"[Passage {idx}]" + (f" {title}" if title else "")
        block = f"{header}\n{text}"

        if max_total_context_chars > 0 and total_chars + len(block) > max_total_context_chars:
            remaining = max_total_context_chars - total_chars
            if remaining > 120:
                blocks.append(block[:remaining].rstrip() + "...")
                used_ids.append(str(p.get("passage_id", "")))
            break

        blocks.append(block)
        used_ids.append(str(p.get("passage_id", "")))
        total_chars += len(block)

    if not blocks:
        return "(No reference passages retrieved.)", []
    return "\n\n".join(blocks), used_ids


def build_rag_messages(
    task: Dict[str, Any],
    passages: List[Dict[str, Any]],
    system_prompt: str = RAG_SYSTEM_PROMPT,
    max_passages: int = 5,
    max_history_messages: int = 6,
    max_passage_chars: int = 2000,
    max_total_context_chars: int = 0,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Construct OpenAI-style chat messages for grounded multi-turn RAG generation."""
    context_block, used_passage_ids = format_passages(
        passages=passages,
        max_passages=max_passages,
        max_passage_chars=max_passage_chars,
        max_total_context_chars=max_total_context_chars,
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    history: List[Dict[str, str]] = task.get("history", [])
    if max_history_messages > 0:
        history = history[-max_history_messages:]
    elif max_history_messages == 0:
        history = []

    for turn in history:
        role = "user" if turn.get("role") == "user" else "assistant"
        text = (turn.get("text") or "").strip()
        if text:
            messages.append({"role": role, "content": text})

    current_question = (task.get("current_query") or "").strip()
    final_user_content = (
        f"Reference Passages:\n{context_block}\n\n"
        f"User Question:\n{current_question}"
    )
    messages.append({"role": "user", "content": final_user_content})
    return messages, used_passage_ids
