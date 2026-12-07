"""LLM-as-a-Judge evaluator for Answer Correctness and Context Faithfulness.

Scores each answer on two 1-5 rubrics:
  - correctness  (1-5): Accuracy & completeness vs. gold reference answer (respecting answerability)
  - faithfulness (1-5): Groundedness in the retrieved passages (penalizes unsupported hallucinations)

Includes deterministic disk caching so re-evaluating unchanged answers costs zero tokens.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.io_utils import read_json, write_json
from src.llm_client import OpenAICompatClient

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, rigorous evaluator for a Multi-Turn Retrieval-Augmented Generation (RAG) benchmark.\n"
    "You will evaluate a Candidate Answer on two criteria, each on an integer scale from 1 to 5:\n\n"
    "1. **correctness** (1-5): How accurate and complete is the Candidate Answer compared to the Reference Answer, "
    "given the conversation history and answerability label?\n"
    "   - 5: Fully accurate, covers the key facts in the reference answer (or properly abstains if UNANSWERABLE).\n"
    "   - 4: Mostly accurate with minor omission or slight imprecision.\n"
    "   - 3: Partially correct, misses significant details or includes minor inaccuracies.\n"
    "   - 2: Mostly incorrect or misses the main point.\n"
    "   - 1: Completely wrong, irrelevant, or contradicts the reference answer.\n\n"
    "2. **faithfulness** (1-5): Are all factual claims in the Candidate Answer strictly supported by the "
    "Retrieved Passages (without hallucinating outside facts)?\n"
    "   - 5: Completely grounded in the retrieved passages (or appropriately abstains when passages lack the answer).\n"
    "   - 4: Almost fully grounded with trivial harmless phrasing.\n"
    "   - 3: Partially grounded, contains some unsupported claims.\n"
    "   - 2: Largely unsupported or contradicts the passages.\n"
    "   - 1: Completely hallucinated / ignores retrieved passages.\n\n"
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    '{"correctness": <int 1-5>, "faithfulness": <int 1-5>, "reason": "<one concise sentence>"}'
)

JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _clamp_score(val: Any) -> int:
    try:
        iv = int(round(float(val)))
    except Exception:
        return 1
    return max(1, min(5, iv))


def _parse_judge_json(raw: str) -> Dict[str, Any]:
    raw = (raw or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = JSON_OBJECT_RE.search(raw)
        if not m:
            return {"correctness": 1, "faithfulness": 1, "reason": f"Unparseable judge output: {raw[:120]}"}
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"correctness": 1, "faithfulness": 1, "reason": f"Malformed JSON: {raw[:120]}"}

    return {
        "correctness": _clamp_score(parsed.get("correctness", 1)),
        "faithfulness": _clamp_score(parsed.get("faithfulness", 1)),
        "reason": str(parsed.get("reason", "")).strip(),
    }


class LLMJudge:
    def __init__(
        self,
        provider: str = "deepseek",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        cache_path: Optional[Path] = None,
    ) -> None:
        self.client = OpenAICompatClient(
            provider=provider, model=model, base_url=base_url
        )
        self.cache_path = cache_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = read_json(cache_path)
            except Exception:
                self._cache = {}

    def _cache_key(self, task_id: str, answer: str, passage_ids: List[str]) -> str:
        payload = f"{self.client.model}||{task_id}||{answer}||{'|'.join(passage_ids)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def save_cache(self) -> None:
        if self.cache_path is not None:
            write_json(self.cache_path, self._cache)

    def score(
        self,
        task: Dict[str, Any],
        candidate_answer: str,
        retrieved_passages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        passage_ids = [str(p.get("passage_id", "")) for p in retrieved_passages]
        ckey = self._cache_key(task["task_id"], candidate_answer, passage_ids)
        if ckey in self._cache:
            return self._cache[ckey]

        history = task.get("history", [])[-4:]
        hist_text = "\n".join(
            f"{'User' if h.get('role') == 'user' else 'Assistant'}: {h.get('text', '').strip()}"
            for h in history
        ) or "(None)"

        ref_answer = (task.get("gold_answers") or ["(No reference answer)"])[0]
        answerability = task.get("metadata", {}).get("answerability", "UNKNOWN")

        passage_blocks = []
        for idx, p in enumerate(retrieved_passages[:5], start=1):
            txt = (p.get("text") or "").strip()[:1200]
            passage_blocks.append(f"[Passage {idx}] {txt}")
        passages_text = "\n\n".join(passage_blocks) if passage_blocks else "(None)"

        user_prompt = (
            f"Answerability Label: {answerability}\n\n"
            f"Conversation History:\n{hist_text}\n\n"
            f"Latest User Question:\n{task.get('current_query', '')}\n\n"
            f"Reference Answer:\n{ref_answer}\n\n"
            f"Retrieved Passages:\n{passages_text}\n\n"
            f"Candidate Answer:\n{candidate_answer}\n\n"
            "Return ONLY the JSON judgment."
        )

        resp = self.client.chat(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=200,
            disable_thinking=self.client.provider == "deepseek" and self.client.model == "deepseek-flash",
        )
        result = _parse_judge_json(resp.content)
        result["judge_model"] = resp.model
        result["judge_tokens"] = resp.total_tokens
        self._cache[ckey] = result
        return result
