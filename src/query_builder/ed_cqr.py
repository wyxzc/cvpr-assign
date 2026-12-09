"""ED-CQR: Evidence-Anchored & Contrastive-Delta Conversational Query Rewriting (Training-Free).

Implements the coupled multi-turn loop:
  Turn t-1 Reranked Evidence D_{t-1}
      --(Confidence Gate: rerank_pos_prob >= theta_conf)--> Gated Evidence
      --(Single-Call Joint LLM: update S_{t-1} + classify transition + emit q+, q-)-->
      --(Stage 1: Coarse Vector Thresholded Contrastive Retrieval: Top-100 -> Top-30)-->
      --(Stage 2: Cross-Encoder Reranker + Lightweight Anti-Rebound Penalty: Top-30 -> Top-5)-->
  Outputs standardized `QueryRecord` and `RetrievedRecord` matching `src/schemas.py`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.retriever.reranker import BaseReranker
from src.schemas import QueryRecord, RetrievedRecord

VALID_TRANSITIONS = ("Drill-down", "Pivot", "Exclusion", "Topic-Reset")
_TRANSITION_LOOKUP = {t.lower(): t for t in VALID_TRANSITIONS}
_TRANSITION_LOOKUP.update(
    {
        "drill_down": "Drill-down",
        "drilldown": "Drill-down",
        "drill down": "Drill-down",
        "topic_reset": "Topic-Reset",
        "topicreset": "Topic-Reset",
        "topic reset": "Topic-Reset",
        "reset": "Topic-Reset",
        "shift": "Pivot",
        "exclude": "Exclusion",
        "negation": "Exclusion",
    }
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class EvidenceMemoryCard:
    """Compact structured cross-turn evidence state card S_{t-1} (~40-80 tokens)."""

    canonical_anchors: List[str] = field(default_factory=list)
    covered_aspects: List[str] = field(default_factory=list)
    latent_hooks: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.canonical_anchors or self.covered_aspects or self.latent_hooks)

    def to_dict(self) -> Dict[str, List[str]]:
        return {
            "canonical_anchors": list(self.canonical_anchors),
            "covered_aspects": list(self.covered_aspects),
            "latent_hooks": list(self.latent_hooks),
        }

    def to_compact_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_raw(cls, raw: Any) -> "EvidenceMemoryCard":
        if not isinstance(raw, dict):
            return cls()

        def _clean_list(val: Any, max_items: int, max_len: int = 80) -> List[str]:
            if not isinstance(val, list):
                return []
            seen = set()
            out: List[str] = []
            for item in val:
                s = " ".join(str(item).strip().split())
                if not s:
                    continue
                if len(s) > max_len:
                    s = s[:max_len].rstrip()
                key = s.lower()
                if key not in seen:
                    seen.add(key)
                    out.append(s)
                if len(out) >= max_items:
                    break
            return out

        return cls(
            canonical_anchors=_clean_list(raw.get("canonical_anchors"), max_items=6),
            covered_aspects=_clean_list(raw.get("covered_aspects"), max_items=5),
            latent_hooks=_clean_list(raw.get("latent_hooks"), max_items=5),
        )


@dataclass
class EDCQRConfig:
    """Hyperparameters and ablation switches for training-free ED-CQR + Reranker."""

    # Retrieval & Rerank pool sizes
    coarse_k: int = 100
    rerank_k: int = 30
    top_k: int = 5

    # Confidence-Gated Evidence Memory (Module 1)
    # evidence_mode:
    #   "attract_repel": zero-contamination clean LLM rewrite + confidence-gated Rocchio vector &
    #                    canonical title anchoring on Drill-down + contrastive repulsion on Pivot/Exclusion
    #   "prompt":        single-call LLM prompt memory card + dual-view anchored_query
    #   "none":          no cross-turn evidence anchoring (ablation)
    evidence_mode: str = "attract_repel"
    use_evidence_memory: bool = True
    use_confidence_gate: bool = True
    conf_threshold: float = 0.65
    max_evidence_passages: int = 2
    max_evidence_chars: int = 700
    use_dual_view: bool = False
    aux_coarse_weight: float = 0.98
    aux_rerank_weight: float = 0.95
    anchor_eta: float = 0.18
    title_anchor_threshold: float = 0.80

    # Polarized Contrastive Differential Scoring (Module 2)
    # negative_stage: "both" | "coarse" | "rerank" | "none"
    negative_stage: str = "both"
    use_threshold: bool = True
    gamma_coarse: float = 0.65
    gamma_rerank: float = 0.55
    lambda_coarse_pivot: float = 0.20
    lambda_coarse_exclusion: float = 0.30
    lambda_rerank_pivot: float = 0.12
    lambda_rerank_exclusion: float = 0.20
    neg_ortho_threshold: float = 0.78

    # LLM Rewriter settings
    skip_turn1: bool = True
    max_history_messages: int = 6
    disable_thinking: bool = True
    temperature: float = 0.0
    max_tokens: int = 320
    method_name: str = "ed_cqr"

    def get_lambdas(self, transition: str) -> Tuple[float, float]:
        """Return `(lam_coarse, lam_rerank)` for the given transition type."""
        if self.negative_stage == "none" or transition in ("Drill-down", "Topic-Reset"):
            return 0.0, 0.0
        if transition == "Pivot":
            lc, lr = self.lambda_coarse_pivot, self.lambda_rerank_pivot
        elif transition == "Exclusion":
            lc, lr = self.lambda_coarse_exclusion, self.lambda_rerank_exclusion
        else:
            return 0.0, 0.0

        if self.negative_stage == "coarse":
            return lc, 0.0
        if self.negative_stage == "rerank":
            return 0.0, lr
        return lc, lr

    def effective_gammas(self) -> Tuple[float, float]:
        if not self.use_threshold:
            return -1.0, 0.0
        return self.gamma_coarse, self.gamma_rerank


ED_CQR_SYSTEM_PROMPT = """You are an expert conversational search query rewriter for a multi-turn RAG system.
At turn t, produce a JSON object containing:
1. `base_query`: A minimal, strictly faithful, self-contained rewrite of `Latest User Message` grounded ONLY in the Conversation History.
2. `anchored_query`: An OPTIONAL corpus-evidence-anchored variant that enriches `base_query` with a missing canonical entity name, acronym, or exact corpus term from `Previous Turn Gated Evidence Passages` / `Prior Evidence Memory Card`. Leave `anchored_query` as "" whenever `base_query` is already self-contained or evidence adds nothing clearly needed!
3. `transition` and `negative_query`: Classify the shift from the IMMEDIATELY PRECEDING turn and emit a strictly disjoint negative focus ONLY when shifting away from or excluding prior focus.
4. `evidence_memory`: Compact, pruned active anchors/aspects/hooks.

CRITICAL RULES:
- `base_query` (MINIMAL INTERVENTION):
  * If `Latest User Message` is ALREADY self-contained and clear (e.g., "Do I get taxed on my retirement income?", "Is it free to open a second bank account?", "Speaking about vaccines, how are they made?"), keep it nearly VERBATIM (only fix obvious typos).
  * Resolve pronouns ("it", "they", "he", "this") and ellipses ("any awards", "what did he do?", "you mean nationwide?") strictly from Conversation History (especially the immediately preceding turn).
  * NEVER add unrequested constraints, narrow sub-entities, locations, or personas (like "as a freelancer", "in Madison County", "for tax purposes") that the user did not ask for!

- `anchored_query` (PRECISION-FIRST CORPUS ANCHORING):
  * Output a non-empty `anchored_query` ONLY if `Previous Turn Gated Evidence Passages` or `Prior Evidence Memory Card` provides a concrete canonical entity name, proper noun, official act/product name, or technical corpus term that is MISSING from `base_query` and genuinely clarifies the user's question (e.g., resolving "the city" -> "city of Monterey Park", "the show" -> "The Office", "the movement" -> "Quit India Movement", or adding an official law/acronym from the evidence).
  * If the gated evidence is noisy, anecdotal, off-topic, or names a DIFFERENT entity than the immediately preceding assistant answer, IGNORE IT and set `anchored_query` to "".
  * If `base_query` is already complete and unambiguous, set `anchored_query` to "".

- `transition` (choose EXACTLY ONE relative to the IMMEDIATELY PRECEDING turn):
  * "Drill-down" (default): Continues or clarifies the same entity/subtopic as the immediately preceding turn. Set `negative_query` to "".
  * "Pivot": Clearly shifts laterally to a DIFFERENT aspect, subtopic, or sibling entity within the broader domain where the immediately preceding turn's passage should NOT dominate. Set `negative_query` to a concise 3-8 word phrase describing ONLY the immediately preceding turn's ALREADY-ANSWERED aspect — it MUST NOT contain the new target aspect of `base_query`.
  * "Exclusion": User EXPLICITLY rejects, corrects, or negates a prior entity/interpretation (e.g., "No, I meant B", "not A", "enough about X"). Set `negative_query` to a concise 3-8 word phrase describing the rejected/excluded item A.
  * "Topic-Reset": Completely unrelated new topic. Keep `base_query` independent of old history, set `anchored_query` to "", `negative_query` to "", and reset `evidence_memory` lists to [].

Output ONLY one valid JSON object (no markdown fences, no commentary):
{
  "evidence_memory": {
    "canonical_anchors": ["up to 5 active canonical entity/term names from relevant evidence/history"],
    "covered_aspects": ["up to 4 brief aspects already answered in the active thread"],
    "latent_hooks": ["up to 4 unexplored related entities/subtopics from relevant evidence"]
  },
  "transition": "Drill-down" | "Pivot" | "Exclusion" | "Topic-Reset",
  "base_query": "minimal faithful standalone query",
  "anchored_query": "",
  "negative_query": ""
}"""


ED_CQR_NO_MEMORY_SYSTEM_PROMPT = """You are an expert conversational search query rewriter for a multi-turn RAG system.
At turn t, produce a minimal, strictly faithful standalone rewrite (`base_query`), classify the transition relative to the immediately preceding turn, and optionally emit a strictly disjoint `negative_query` to avoid stale retrieval.

Rules:
1. If `Latest User Message` is already self-contained and clear, keep it nearly verbatim. Otherwise resolve pronouns, ellipses, typos, and vague references faithfully using the immediately preceding conversation turns without adding unrequested constraints.
2. Choose EXACTLY ONE `transition` relative to the immediately preceding turn:
   - "Drill-down" (default for follow-ups/clarifications on the same thread): set `negative_query` to "".
   - "Pivot" (shifts laterally to a distinct aspect/subtopic within the domain): set `negative_query` to a concise 3-8 word phrase describing ONLY the immediately preceding turn's already-answered aspect (strictly disjoint from the new target of `base_query`).
   - "Exclusion" (explicitly rejects/corrects a prior entity or interpretation): set `negative_query` to a concise 3-8 word phrase describing the rejected item.
   - "Topic-Reset" (completely unrelated new topic): do NOT inject old entities; set `negative_query` to "".

Output ONLY one valid JSON object (no markdown fences, no commentary):
{
  "transition": "Drill-down" | "Pivot" | "Exclusion" | "Topic-Reset",
  "base_query": "minimal faithful standalone query",
  "negative_query": ""
}"""


def format_gated_evidence(
    passages: List[Dict[str, Any]],
    max_passages: int = 2,
    max_chars: int = 750,
) -> str:
    if not passages:
        return "(No high-confidence evidence from previous turn; rely only on conversation history.)"
    blocks: List[str] = []
    for idx, p in enumerate(passages[:max_passages], start=1):
        title = (p.get("title") or "").strip()
        text = " ".join((p.get("text") or "").split())
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "..."
        conf = p.get("rerank_pos_prob", p.get("score", 0.0))
        header = f"[E{idx} | conf={float(conf):.2f}]"
        if title:
            header += f" {title}"
        blocks.append(f"{header}\n{text}")
    return "\n\n".join(blocks)


def build_ed_cqr_messages(
    task: Dict[str, Any],
    memory_card: EvidenceMemoryCard,
    prev_gated_passages: List[Dict[str, Any]],
    config: EDCQRConfig,
) -> List[Dict[str, str]]:
    history: List[Dict[str, str]] = task.get("history", [])
    recent = (
        history[-config.max_history_messages :]
        if config.max_history_messages > 0
        else history
    )
    hist_lines: List[str] = []
    for turn in recent:
        role = "User" if turn.get("role") == "user" else "Assistant"
        text = " ".join((turn.get("text") or "").split())
        if len(text) > 500:
            text = text[:500].rsplit(" ", 1)[0] + "..."
        hist_lines.append(f"{role}: {text}")
    hist_block = "\n".join(hist_lines) if hist_lines else "(None)"
    current = (task.get("current_query") or "").strip()

    use_prompt_mem = config.use_evidence_memory and config.evidence_mode == "prompt"
    if use_prompt_mem:
        mem_str = memory_card.to_compact_json() if not memory_card.is_empty() else "(Empty)"
        ev_str = format_gated_evidence(
            prev_gated_passages,
            max_passages=config.max_evidence_passages,
            max_chars=config.max_evidence_chars,
        )
        user_prompt = (
            f"Conversation History (most recent turns):\n{hist_block}\n\n"
            f"Prior Evidence Memory Card (prune outdated items):\n{mem_str}\n\n"
            f"Previous Turn Gated Evidence Passages (for canonical term grounding only):\n{ev_str}\n\n"
            f"Latest User Message:\n{current}\n\n"
            "Return the JSON object:"
        )
        system_prompt = ED_CQR_SYSTEM_PROMPT
    else:
        user_prompt = (
            f"Conversation History:\n{hist_block}\n\n"
            f"Latest User Message:\n{current}\n\n"
            "Return the JSON object:"
        )
        system_prompt = ED_CQR_NO_MEMORY_SYSTEM_PROMPT

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = THINK_TAG_RE.sub("", raw_text or "").strip()
    fence = CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    # Try direct load
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Extract outermost balanced JSON object
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    return None


@dataclass
class ParsedEDCQROutput:
    transition: str
    positive_query: str
    negative_query: str
    evidence_memory: EvidenceMemoryCard
    parse_ok: bool
    anchored_query: str = ""


def parse_ed_cqr_output(
    raw_content: str,
    fallback_query: str,
    prev_memory: EvidenceMemoryCard,
) -> ParsedEDCQROutput:
    obj = _extract_json_object(raw_content)
    if obj is None:
        return ParsedEDCQROutput(
            transition="Drill-down",
            positive_query=fallback_query,
            anchored_query="",
            negative_query="",
            evidence_memory=prev_memory,
            parse_ok=False,
        )

    raw_trans = str(obj.get("transition") or "").strip().lower()
    transition = _TRANSITION_LOOKUP.get(raw_trans, "Drill-down")

    pos_q = (
        str(obj.get("base_query") or obj.get("positive_query") or obj.get("query") or "")
        .strip()
        .strip('"')
        .strip("'")
    )
    if not pos_q:
        pos_q = fallback_query

    anc_q = str(obj.get("anchored_query") or "").strip().strip('"').strip("'")
    if transition == "Topic-Reset" or anc_q.lower() in ("none", "null", "n/a", "empty", pos_q.lower()):
        anc_q = ""

    neg_q = str(obj.get("negative_query") or "").strip().strip('"').strip("'")
    if transition in ("Drill-down", "Topic-Reset"):
        neg_q = ""
    elif neg_q.lower() in ("none", "null", "n/a", "empty", pos_q.lower()):
        neg_q = ""

    if transition == "Topic-Reset":
        new_mem = EvidenceMemoryCard()
    elif "evidence_memory" in obj and isinstance(obj["evidence_memory"], dict):
        new_mem = EvidenceMemoryCard.from_raw(obj["evidence_memory"])
    else:
        new_mem = prev_memory

    return ParsedEDCQROutput(
        transition=transition,
        positive_query=pos_q,
        anchored_query=anc_q,
        negative_query=neg_q,
        evidence_memory=new_mem,
        parse_ok=True,
    )


def build_title_anchored_query(
    pos_query: str,
    prev_gated_passages: List[Dict[str, Any]],
    threshold: float = 0.80,
) -> str:
    """Build a zero-contamination canonical title-anchored view from turn t-1's top gated passage."""
    if not prev_gated_passages or not pos_query:
        return ""
    top = prev_gated_passages[0]
    conf = float(top.get("rerank_pos_prob", top.get("score", 0.0)))
    if conf < threshold:
        return ""
    title = " ".join((top.get("title") or "").strip().split())
    if len(title) < 3 or len(title) > 65:
        return ""
    q_low = pos_query.lower()
    t_low = title.lower()
    if t_low in q_low:
        return ""
    # Skip if most content words of title already appear in pos_query
    t_words = [w for w in re.findall(r"[a-z0-9]+", t_low) if len(w) >= 3]
    if not t_words:
        return ""
    overlap = sum(1 for w in t_words if w in q_low)
    if overlap / len(t_words) >= 0.7:
        return ""
    return f"{title}: {pos_query}"


def select_gated_evidence(
    passages: List[Dict[str, Any]],
    config: EDCQRConfig,
) -> List[Dict[str, Any]]:
    """Apply Reranker confidence gating to select trustworthy evidence for next turn."""
    if not passages or not config.use_evidence_memory or config.evidence_mode == "none":
        return []
    # Sort by positive reranker probability (not penalized score) so evidence quality reflects relevance
    ordered = sorted(
        passages,
        key=lambda p: float(p.get("rerank_pos_prob", p.get("score", 0.0))),
        reverse=True,
    )
    if not config.use_confidence_gate:
        return ordered[: config.max_evidence_passages]
    gated = [
        p
        for p in ordered
        if float(p.get("rerank_pos_prob", p.get("score", 0.0))) >= config.conf_threshold
    ]
    return gated[: config.max_evidence_passages]


class EDCQRConversationRunner:
    """Runs ED-CQR sequentially across turns of a single conversation."""

    def __init__(
        self,
        client: Any,
        retriever: Any,
        reranker: Optional[BaseReranker],
        config: EDCQRConfig,
        retriever_label: str = "ed_cqr_bge_rerank",
    ) -> None:
        self.client = client
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.retriever_label = retriever_label

    def run_conversation(
        self,
        conv_tasks: List[Dict[str, Any]],
        reused_queries: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Process one conversation ordered by `turn_id`, returning `(query_records, retrieved_records)`."""
        ordered = sorted(conv_tasks, key=lambda t: int(t["turn_id"]))
        memory_card = EvidenceMemoryCard()
        prev_gated_passages: List[Dict[str, Any]] = []

        query_records: List[Dict[str, Any]] = []
        retrieved_records: List[Dict[str, Any]] = []
        gamma_coarse, gamma_rerank = self.config.effective_gammas()

        for task in ordered:
            tid = task["task_id"]
            dom = task.get("domain", "")
            history = task.get("history", [])
            current = (task.get("current_query") or "").strip()

            # --- Step 1: Query Rewriting (+ Joint Evidence Memory Update or Cached Replay) ---
            if reused_queries is not None and tid in reused_queries:
                cached = reused_queries[tid]
                ex = cached.get("extra", {})
                parsed = ParsedEDCQROutput(
                    transition=ex.get("transition", "Drill-down"),
                    positive_query=cached.get("query") or current,
                    anchored_query=ex.get("anchored_query", ""),
                    negative_query=ex.get("negative_query", ""),
                    evidence_memory=EvidenceMemoryCard.from_raw(ex.get("evidence_memory")),
                    parse_ok=bool(ex.get("parse_ok", True)),
                )
                q_latency_ms = float(cached.get("latency_ms", 0.0) or 0.0)
                prompt_tokens = int(cached.get("prompt_tokens", 0) or 0)
                completion_tokens = int(cached.get("completion_tokens", 0) or 0)
                model_used = str(ex.get("model", ""))
                skipped_turn1 = bool(ex.get("skipped_turn1", not history))
            elif self.config.skip_turn1 and not history:
                parsed = ParsedEDCQROutput(
                    transition="Topic-Reset",
                    positive_query=current,
                    negative_query="",
                    evidence_memory=EvidenceMemoryCard(),
                    parse_ok=True,
                )
                q_latency_ms = 0.0
                prompt_tokens = 0
                completion_tokens = 0
                model_used = ""
                skipped_turn1 = True
            else:
                messages = build_ed_cqr_messages(
                    task=task,
                    memory_card=memory_card,
                    prev_gated_passages=prev_gated_passages,
                    config=self.config,
                )
                resp = self.client.chat(
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    disable_thinking=self.config.disable_thinking,
                )
                parsed = parse_ed_cqr_output(
                    raw_content=resp.content,
                    fallback_query=current,
                    prev_memory=memory_card,
                )
                q_latency_ms = resp.latency_ms
                prompt_tokens = resp.prompt_tokens
                completion_tokens = resp.completion_tokens
                model_used = resp.model
                skipped_turn1 = False

            memory_card = parsed.evidence_memory
            lam_coarse, lam_rerank = self.config.get_lambdas(parsed.transition)
            if not parsed.negative_query:
                lam_coarse, lam_rerank = 0.0, 0.0

            # Module 1: Evidence Anchoring (Attract-Repel vs Prompt mode)
            anchor_pids: List[str] = []
            anchor_eta_eff = 0.0
            aux_q = ""
            if self.config.use_evidence_memory and self.config.evidence_mode == "attract_repel":
                if parsed.transition == "Drill-down" and prev_gated_passages:
                    anchor_pids = [p["passage_id"] for p in prev_gated_passages]
                    anchor_eta_eff = self.config.anchor_eta
                    if self.config.use_dual_view:
                        aux_q = build_title_anchored_query(
                            parsed.positive_query,
                            prev_gated_passages,
                            threshold=self.config.title_anchor_threshold,
                        )
            elif self.config.use_evidence_memory and self.config.evidence_mode == "prompt":
                if self.config.use_dual_view:
                    aux_q = parsed.anchored_query

            q_rec = QueryRecord(
                task_id=tid,
                domain=dom,
                query=parsed.positive_query,
                method=self.config.method_name,
                latency_ms=round(q_latency_ms, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                extra={
                    "raw_query": current,
                    "anchored_query": aux_q,
                    "anchor_passage_ids": anchor_pids,
                    "anchor_eta": anchor_eta_eff,
                    "transition": parsed.transition,
                    "negative_query": parsed.negative_query,
                    "evidence_memory": memory_card.to_dict(),
                    "num_prev_gated_evidence": len(prev_gated_passages),
                    "lam_coarse": lam_coarse,
                    "lam_rerank": lam_rerank,
                    "parse_ok": parsed.parse_ok,
                    "skipped_turn1": skipped_turn1,
                    "model": model_used,
                },
            ).to_dict()
            query_records.append(q_rec)

            # --- Step 2: Dual-View Coarse Retrieval & Orthogonality-Guarded Contrastive Reranking ---
            t_ret = time.perf_counter()
            if self.reranker is not None:
                stage1_k = max(self.config.rerank_k, self.config.top_k)
            else:
                stage1_k = self.config.top_k

            neg_guard_triggered = False
            if hasattr(self.retriever, "retrieve_contrastive"):
                candidates = self.retriever.retrieve_contrastive(
                    pos_query=parsed.positive_query,
                    neg_query=parsed.negative_query,
                    top_k=stage1_k,
                    coarse_k=max(self.config.coarse_k, stage1_k),
                    lam=lam_coarse,
                    gamma=gamma_coarse,
                    aux_pos_query=aux_q,
                    aux_weight=self.config.aux_coarse_weight,
                    neg_ortho_threshold=self.config.neg_ortho_threshold,
                    anchor_passage_ids=anchor_pids if anchor_eta_eff > 0.0 else None,
                    anchor_eta=anchor_eta_eff,
                )
                if candidates and candidates[0].get("neg_guard_triggered"):
                    neg_guard_triggered = True
            else:
                candidates = self.retriever.retrieve(parsed.positive_query, top_k=stage1_k)

            effective_lam_rerank = 0.0 if neg_guard_triggered else lam_rerank
            if self.reranker is not None:
                final_passages = self.reranker.rerank(
                    pos_query=parsed.positive_query,
                    candidates=candidates,
                    top_k=self.config.top_k,
                    neg_query=parsed.negative_query,
                    lam=effective_lam_rerank,
                    gamma=gamma_rerank,
                    aux_pos_query=aux_q,
                    aux_weight=self.config.aux_rerank_weight,
                )
            else:
                final_passages = candidates[: self.config.top_k]

            ret_latency_ms = (time.perf_counter() - t_ret) * 1000.0

            ret_rec = RetrievedRecord(
                task_id=tid,
                domain=dom,
                query=parsed.positive_query,
                retriever_name=self.retriever_label,
                retrieved_passages=final_passages,
                latency_ms=round(ret_latency_ms, 3),
                query_latency_ms=round(q_latency_ms, 2),
                extra={
                    "anchored_query": aux_q,
                    "transition": parsed.transition,
                    "negative_query": parsed.negative_query,
                    "lam_coarse": lam_coarse,
                    "lam_rerank": effective_lam_rerank,
                    "neg_guard_triggered": neg_guard_triggered,
                    "top1_rerank_pos_prob": (
                        final_passages[0].get("rerank_pos_prob", final_passages[0].get("score", 0.0))
                        if final_passages
                        else 0.0
                    ),
                },
            ).to_dict()
            retrieved_records.append(ret_rec)

            # --- Step 3: Confidence Gate Update for Turn t+1 ---
            prev_gated_passages = select_gated_evidence(final_passages, self.config)

        return query_records, retrieved_records
