"""Unit tests for ED-CQR memory card, parser, contrastive scoring, reranker, and multi-turn loop."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence

from src.llm_client import LLMResponse
from src.query_builder.ed_cqr import (
    EDCQRConfig,
    EDCQRConversationRunner,
    EvidenceMemoryCard,
    parse_ed_cqr_output,
    select_gated_evidence,
)
from src.retriever.reranker import BaseReranker, thresholded_contrastive_scores
from src.schemas import validate_records


class DummyReranker(BaseReranker):
    model_name = "dummy-reranker"

    def __init__(self, score_fn):
        self.score_fn = score_fn
        self.calls: List[str] = []

    def score_pairs(self, query: str, passages: Sequence[str]) -> List[float]:
        self.calls.append(query)
        return [float(self.score_fn(query, p)) for p in passages]


class DummyContrastiveRetriever:
    def __init__(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        self.last_call: Dict[str, Any] = {}

    def retrieve_contrastive(
        self,
        pos_query: str,
        neg_query: str = "",
        top_k: int = 30,
        coarse_k: int = 100,
        lam: float = 0.0,
        gamma: float = 0.65,
        aux_pos_query: str = "",
        aux_weight: float = 0.98,
        neg_ortho_threshold: float = 0.78,
        anchor_passage_ids: Optional[List[str]] = None,
        anchor_eta: float = 0.0,
    ) -> List[Dict[str, Any]]:
        self.last_call = {
            "pos_query": pos_query,
            "neg_query": neg_query,
            "lam": lam,
            "gamma": gamma,
        }
        pos_scores = [0.85 if d["tag"] in pos_query.lower() else 0.75 for d in self.docs]
        neg_scores = (
            [0.90 if d["tag"] in neg_query.lower() else 0.30 for d in self.docs]
            if (neg_query and lam > 0)
            else None
        )
        final = thresholded_contrastive_scores(pos_scores, neg_scores, lam=lam, gamma=gamma)
        order = sorted(range(len(self.docs)), key=lambda i: final[i], reverse=True)
        out = []
        for rank, i in enumerate(order[:top_k], start=1):
            d = self.docs[i]
            out.append(
                {
                    "passage_id": d["passage_id"],
                    "doc_id": d["doc_id"],
                    "title": d["title"],
                    "text": d["text"],
                    "score": round(final[i], 6),
                    "rank": rank,
                    "coarse_pos_score": round(pos_scores[i], 6),
                    "coarse_neg_score": round(neg_scores[i], 6) if neg_scores else 0.0,
                }
            )
        return out


class SequenceLLMClient:
    def __init__(self, responses: List[str]):
        self._responses = list(responses)
        self.prompts: List[List[Dict[str, str]]] = []

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.prompts.append(messages)
        content = self._responses.pop(0)
        return LLMResponse(
            content=content,
            model="mock-qwen3-8b",
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            latency_ms=12.5,
        )


def test_thresholded_contrastive_scores():
    # Passage 0: high pos (0.82), high neg (0.90 > 0.65) -> penalized by 0.4 * 0.25 = 0.10 -> 0.72
    # Passage 1: slightly lower pos (0.78), low neg (0.50 <= 0.65) -> zero penalty -> 0.78 (wins!)
    scores = thresholded_contrastive_scores(
        pos_scores=[0.82, 0.78],
        neg_scores=[0.90, 0.50],
        lam=0.4,
        gamma=0.65,
    )
    assert math.isclose(scores[0], 0.72, rel_tol=1e-6)
    assert math.isclose(scores[1], 0.78, rel_tol=1e-6)
    assert scores[1] > scores[0]

    # When lam=0, scores are unchanged
    unchanged = thresholded_contrastive_scores([0.82, 0.78], [0.90, 0.50], lam=0.0, gamma=0.65)
    assert unchanged == [0.82, 0.78]


def test_reranker_anti_rebound_penalty():
    def score_fn(q: str, p: str) -> float:
        ql = q.lower()
        pl = p.lower()
        if "consumption" in ql:
            return 0.92 if "consumption" in pl else 0.12
        if "experimentation" in ql:
            # Stale passage slightly beats new passage on pos score before penalty
            return 0.76 if "consumption" in pl else 0.72
        return 0.1

    reranker = DummyReranker(score_fn)
    cands = [
        {"passage_id": "p_stale", "doc_id": "d1", "title": "Food", "text": "Guinea pigs raised for human consumption.", "score": 0.8},
        {"passage_id": "p_new", "doc_id": "d2", "title": "Idiom", "text": "Human guinea pig refers to medical experimentation.", "score": 0.79},
    ]
    # Without negative penalty, p_stale stays rank 1
    no_neg = reranker.rerank("human guinea pig experimentation", cands, top_k=2, neg_query="", lam=0.0)
    assert no_neg[0]["passage_id"] == "p_stale"

    # With negative penalty (lam=0.25, gamma=0.50), p_stale gets 0.76 - 0.25*(0.92-0.50) = 0.655 < 0.72
    with_neg = reranker.rerank(
        "human guinea pig experimentation",
        cands,
        top_k=2,
        neg_query="guinea pigs human consumption",
        lam=0.25,
        gamma=0.50,
    )
    assert with_neg[0]["passage_id"] == "p_new"
    assert math.isclose(with_neg[0]["score"], 0.72, rel_tol=1e-6)
    assert math.isclose(with_neg[1]["score"], 0.655, rel_tol=1e-6)


def test_parse_ed_cqr_output_variants():
    prev = EvidenceMemoryCard(canonical_anchors=["Old Anchor"])

    # Valid fenced JSON with think tag
    raw = """<think>reasoning</think>
```json
{
  "evidence_memory": {
    "canonical_anchors": ["Quit India Movement", "Vallabhbhai Patel"],
    "covered_aspects": ["arrest in 1942"],
    "latent_hooks": ["Congress Working Committee"]
  },
  "transition": "pivot",
  "positive_query": "Role of Sardar Vallabhbhai Patel in Quit India Movement",
  "negative_query": "Mahatma Gandhi arrest in 1942"
}
```"""
    parsed = parse_ed_cqr_output(raw, fallback_query="who is Patel?", prev_memory=prev)
    assert parsed.parse_ok
    assert parsed.transition == "Pivot"
    assert "Vallabhbhai Patel" in parsed.positive_query
    assert parsed.negative_query == "Mahatma Gandhi arrest in 1942"
    assert parsed.evidence_memory.canonical_anchors == ["Quit India Movement", "Vallabhbhai Patel"]

    # Drill-down must clear negative_query even if LLM emits one
    raw_dd = json.dumps(
        {
            "transition": "Drill-down",
            "positive_query": "Details of Quit India Movement",
            "negative_query": "should be cleared",
            "evidence_memory": {"canonical_anchors": ["Quit India Movement"]},
        }
    )
    p_dd = parse_ed_cqr_output(raw_dd, fallback_query="tell me more", prev_memory=prev)
    assert p_dd.transition == "Drill-down"
    assert p_dd.negative_query == ""

    # Topic-Reset must clear both memory card and negative_query
    raw_tr = json.dumps(
        {
            "transition": "Topic-Reset",
            "positive_query": "How does photosynthesis work?",
            "negative_query": "old topic",
            "evidence_memory": {"canonical_anchors": ["Should Be Cleared"]},
        }
    )
    p_tr = parse_ed_cqr_output(raw_tr, fallback_query="photosynthesis", prev_memory=prev)
    assert p_tr.transition == "Topic-Reset"
    assert p_tr.negative_query == ""
    assert p_tr.evidence_memory.is_empty()

    # Malformed output falls back safely
    p_bad = parse_ed_cqr_output("not json at all", fallback_query="raw q", prev_memory=prev)
    assert not p_bad.parse_ok
    assert p_bad.positive_query == "raw q"
    assert p_bad.evidence_memory.canonical_anchors == ["Old Anchor"]


def test_confidence_gate_and_full_conversation_loop():
    docs = [
        {"passage_id": "p_food", "doc_id": "d1", "tag": "consumption", "title": "Diet", "text": "Guinea pigs raised for human consumption in Peru."},
        {"passage_id": "p_exp", "doc_id": "d2", "tag": "experimentation", "title": "Research", "text": "Human guinea pig idiom in medical experimentation."},
        {"passage_id": "p_solar", "doc_id": "d3", "tag": "solar", "title": "Astronomy", "text": "Solar eclipses occur when the Moon blocks the Sun."},
    ]
    retriever = DummyContrastiveRetriever(docs)

    def rerank_score(q: str, p: str) -> float:
        ql, pl = q.lower(), p.lower()
        if "consumption" in ql and "consumption" in pl:
            return 0.88
        if "experimentation" in ql and "experimentation" in pl:
            return 0.80
        if "experimentation" in ql and "consumption" in pl:
            return 0.82  # Stale passage tries to rebound!
        if "solar" in ql and "solar" in pl:
            return 0.91
        return 0.10

    reranker = DummyReranker(rerank_score)

    llm_outputs = [
        # Turn 2: Exclusion / Pivot from consumption -> experimentation
        json.dumps(
            {
                "evidence_memory": {
                    "canonical_anchors": ["guinea pigs", "Peru"],
                    "covered_aspects": ["human consumption"],
                    "latent_hooks": ["medical experimentation"],
                },
                "transition": "Exclusion",
                "positive_query": "human guinea pig medical experimentation",
                "negative_query": "guinea pigs human consumption",
            }
        ),
        # Turn 3: Topic-Reset to solar eclipse
        json.dumps(
            {
                "evidence_memory": {"canonical_anchors": [], "covered_aspects": [], "latent_hooks": []},
                "transition": "Topic-Reset",
                "positive_query": "How do solar eclipses happen?",
                "negative_query": "",
            }
        ),
    ]
    client = SequenceLLMClient(llm_outputs)
    cfg = EDCQRConfig(evidence_mode="prompt", conf_threshold=0.50, top_k=2, rerank_k=3, coarse_k=3)
    runner = EDCQRConversationRunner(client=client, retriever=retriever, reranker=reranker, config=cfg)

    conv_tasks = [
        {
            "task_id": "c1<::>1",
            "conv_id": "c1",
            "turn_id": 1,
            "domain": "clapnq",
            "history": [],
            "current_query": "Are guinea pigs raised for human consumption?",
        },
        {
            "task_id": "c1<::>2",
            "conv_id": "c1",
            "turn_id": 2,
            "domain": "clapnq",
            "history": [
                {"role": "user", "text": "Are guinea pigs raised for human consumption?"},
                {"role": "assistant", "text": "Yes, in Peru."},
            ],
            "current_query": "No, I meant human guinea pig",
        },
        {
            "task_id": "c1<::>3",
            "conv_id": "c1",
            "turn_id": 3,
            "domain": "clapnq",
            "history": [
                {"role": "user", "text": "Are guinea pigs raised for human consumption?"},
                {"role": "assistant", "text": "Yes, in Peru."},
                {"role": "user", "text": "No, I meant human guinea pig"},
                {"role": "assistant", "text": "It refers to experimentation."},
            ],
            "current_query": "Completely unrelated: how do solar eclipses happen?",
        },
    ]

    q_recs, r_recs = runner.run_conversation(conv_tasks)
    assert len(q_recs) == 3 and len(r_recs) == 3

    # Schema contracts must pass cleanly
    ok_q, errs_q = validate_records(q_recs, "queries", expected_task_ids={"c1<::>1", "c1<::>2", "c1<::>3"})
    ok_r, errs_r = validate_records(r_recs, "retrieved", expected_task_ids={"c1<::>1", "c1<::>2", "c1<::>3"})
    assert ok_q, errs_q
    assert ok_r, errs_r

    # Turn 1 skipped LLM and passed gated evidence p_food (0.88 >= 0.50) into Turn 2 prompt
    assert q_recs[0]["extra"]["skipped_turn1"] is True
    assert "Guinea pigs raised for human consumption in Peru" in client.prompts[0][1]["content"]

    # Turn 2 pushed p_exp above stale p_food via anti-rebound penalty
    assert r_recs[1]["retrieved_passages"][0]["passage_id"] == "p_exp"
    assert q_recs[1]["extra"]["transition"] == "Exclusion"

    # Turn 3 Topic-Reset cleared memory and retrieved p_solar
    assert q_recs[2]["extra"]["transition"] == "Topic-Reset"
    assert q_recs[2]["extra"]["evidence_memory"] == {
        "canonical_anchors": [],
        "covered_aspects": [],
        "latent_hooks": [],
    }
    assert r_recs[2]["retrieved_passages"][0]["passage_id"] == "p_solar"

    # Verify confidence gate blocks low-confidence passages
    low_passages = [{"passage_id": "p_low", "rerank_pos_prob": 0.12, "text": "noise"}]
    assert select_gated_evidence(low_passages, cfg) == []
    cfg_no_gate = EDCQRConfig(use_confidence_gate=False)
    assert len(select_gated_evidence(low_passages, cfg_no_gate)) == 1


def test_dual_view_reranker_fusion():
    def score_fn(q: str, p: str) -> float:
        ql, pl = q.lower(), p.lower()
        if "monterey park" in ql and "monterey park" in pl:
            return 0.94
        if "bank account" in ql and "bank account" in pl and "freelancer" not in pl:
            return 0.92
        if "freelancer" in ql and "freelancer" in pl:
            return 0.72
        return 0.20

    rr = DummyReranker(score_fn)

    # Case 1: Missing corpus anchor recovered via aux_pos_query
    cands1 = [
        {"passage_id": "p_generic", "doc_id": "d1", "title": "City", "text": "Generic city suppliers.", "score": 0.6},
        {"passage_id": "p_gold", "doc_id": "d2", "title": "Water", "text": "Water suppliers for Monterey Park.", "score": 0.55},
    ]
    res1 = rr.rerank(
        pos_query="What are the suppliers for the city?",
        aux_pos_query="What are the water suppliers for the city of Monterey Park?",
        candidates=cands1,
        top_k=2,
    )
    assert res1[0]["passage_id"] == "p_gold"

    # Case 2: Over-specialized aux_pos_query cannot override high-confidence base_query
    cands2 = [
        {"passage_id": "p_gold_general", "doc_id": "d3", "title": "Bank", "text": "Opening a second bank account is free.", "score": 0.8},
        {"passage_id": "p_noisy_spec", "doc_id": "d4", "title": "Freelance", "text": "Freelancer bank account fees.", "score": 0.7},
    ]
    res2 = rr.rerank(
        pos_query="Is it free to open a second bank account?",
        aux_pos_query="Fees to open a second bank account as a freelancer",
        candidates=cands2,
        top_k=2,
    )
    assert res2[0]["passage_id"] == "p_gold_general"
