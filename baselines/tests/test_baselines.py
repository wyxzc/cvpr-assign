"""Unit tests for standalone LLM4CS-RAR and ICR baseline reproductions."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from baselines.chiq.method import CHIQConfig, retrieve_chiq_for_task, run_chiq_ad
from baselines.chiq.prompts import parse_chiq_rewrite, parse_enhancement_output
from baselines.icr.method import ICRConfig, prrf_fuse, retrieve_icr_for_task, run_icr_trajectory
from baselines.icr.prompts import parse_clarification_output, parse_rewrite_output
from baselines.llm4cs_rar.method import LLM4CSRARConfig, aggregate_rar_vectors, retrieve_rar_for_task
from baselines.llm4cs_rar.prompts import parse_rar_completion
from src.llm_client import LLMResponse
from src.schemas import QueryRecord, RetrievedRecord, validate_records


class _DummyClient:
    def __init__(self, replies: List[str]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> LLMResponse:
        text = self._replies[self.calls] if self.calls < len(self._replies) else "[Stop]"
        self.calls += 1
        return LLMResponse(
            content=text,
            model="dummy-qwen3-8b",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            latency_ms=10.0,
        )


class _DummyRetriever:
    def __init__(self) -> None:
        self.passages = [
            {"passage_id": "p1", "doc_id": "d1", "score": 0.9, "rank": 1, "title": "T1", "text": "alpha"},
            {"passage_id": "p2", "doc_id": "d2", "score": 0.8, "rank": 2, "title": "T2", "text": "beta"},
            {"passage_id": "p3", "doc_id": "d3", "score": 0.7, "rank": 3, "title": "T3", "text": "gamma"},
        ]

    def encode_texts(self, texts: Sequence[str], is_query: bool = True) -> np.ndarray:
        out = []
        for idx, t in enumerate(texts):
            v = np.array([1.0 + 0.1 * idx, 0.5 if is_query else 0.2, 0.3], dtype=np.float32)
            v = v / np.linalg.norm(v)
            out.append(v)
        return np.vstack(out)

    def search_by_vector(self, vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        return [dict(p) for p in self.passages[:top_k]]

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if "final" in query.lower():
            order = [self.passages[2], self.passages[0], self.passages[1]]
        else:
            order = [self.passages[0], self.passages[1], self.passages[2]]
        out = []
        for rank, p in enumerate(order[:top_k], start=1):
            rec = dict(p)
            rec["rank"] = rank
            out.append(rec)
        return out


class _DummyReranker:
    def rerank(self, pos_query: str, candidates: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        out = []
        for rank, c in enumerate(reversed(candidates[:top_k]), start=1):
            rec = dict(c)
            rec["rank"] = rank
            rec["score"] = round(1.0 / rank, 4)
            out.append(rec)
        return out


def test_parse_rar_completion_variants() -> None:
    raw = (
        "<think>internal</think>\n"
        "Thought: 'it' refers to Canberra.\n"
        "Rewrite: What is the population of Canberra?\n"
        "Response: Canberra has a population of over 450,000 people."
    )
    res = parse_rar_completion(raw, fallback_query="fallback")
    assert res.parse_ok is True
    assert res.rewrite == "What is the population of Canberra?"
    assert "450,000" in res.response

    raw_md = "**Thought:** x\n**Rewrite:** Query A\n**Response:** Passage A"
    res2 = parse_rar_completion(raw_md, fallback_query="fallback")
    assert res2.parse_ok is True
    assert res2.rewrite == "Query A"
    assert res2.response == "Passage A"

    raw_json = '{"thought": "t", "rewrite": "Q json", "response": "R json"}'
    res3 = parse_rar_completion(raw_json, fallback_query="fallback")
    assert res3.parse_ok is True
    assert res3.rewrite == "Q json"
    assert res3.response == "R json"


def test_aggregate_rar_vectors_mean_maxprob_sc() -> None:
    q_embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    r_embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    has_resp = [True, True, True]

    mean_vec, cons_idx = aggregate_rar_vectors(q_embs, r_embs, has_resp, aggregation="mean")
    assert np.isclose(np.linalg.norm(mean_vec), 1.0, atol=1e-5)
    # 2 out of 3 samples point along axis 1, so consensus index must be 1 or 2
    assert cons_idx in (1, 2)

    mp_vec, mp_idx = aggregate_rar_vectors(q_embs, r_embs, has_resp, aggregation="maxprob")
    assert mp_idx == 0
    assert np.allclose(mp_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)

    sc_vec, sc_idx = aggregate_rar_vectors(q_embs, r_embs, has_resp, aggregation="sc")
    assert sc_idx in (1, 2)
    assert np.allclose(sc_vec, np.array([0.0, 1.0, 0.0], dtype=np.float32), atol=1e-5)


def test_icr_parsing_and_trajectory() -> None:
    assert parse_clarification_output("<think>ok</think>[Stop]") is None
    assert parse_clarification_output("No further clarification is needed.") is None
    assert (
        parse_clarification_output("[Clarification]: What does 'they' refer to?")
        == "What does 'they' refer to?"
    )
    assert (
        parse_rewrite_output("[Rewrite]: How long did Apollo 11 astronauts stay on the Moon?", "fb")
        == "How long did Apollo 11 astronauts stay on the Moon?"
    )

    client = _DummyClient(
        [
            "[Clarification]: Who does 'they' refer to?",
            "[Rewrite]: How long did Apollo 11 astronauts stay there?",
            "[Clarification]: What location does 'there' refer to?",
            "[Rewrite]: How long did Apollo 11 astronauts stay on the Moon?",
            "[Stop]",
        ]
    )
    task = {
        "task_id": "t1",
        "domain": "clapnq",
        "history": [
            {"role": "user", "text": "Tell me about Apollo 11."},
            {"role": "assistant", "text": "Apollo 11 landed astronauts on the Moon in 1969."},
        ],
        "current_query": "How long did they stay there?",
    }
    cfg = ICRConfig(max_iters=3)
    traj = run_icr_trajectory(client=client, task=task, config=cfg)
    assert len(traj.steps) == 2
    assert traj.stop_reason == "clarifier_stop"
    assert traj.final_query == "How long did Apollo 11 astronauts stay on the Moon?"
    assert len(traj.rewrites) == 2


def test_prrf_equation_exact_weights() -> None:
    # Iter 1 ranks p1 #1, p2 #2
    # Iter 2 ranks p2 #1, p1 #2
    # With PRRF (k=60):
    #   p1 = 1/(1+60) + 2/(2+60) = 1/61 + 2/62 = 0.016393 + 0.032258 = 0.048651
    #   p2 = 1/(2+60) + 2/(1+60) = 1/62 + 2/61 = 0.016129 + 0.032787 = 0.048916
    # So p2 MUST beat p1 because later iteration (i=2) has higher weight!
    l1 = [
        {"passage_id": "p1", "doc_id": "d1", "score": 0.9, "rank": 1, "text": "a"},
        {"passage_id": "p2", "doc_id": "d2", "score": 0.8, "rank": 2, "text": "b"},
    ]
    l2 = [
        {"passage_id": "p2", "doc_id": "d2", "score": 0.9, "rank": 1, "text": "b"},
        {"passage_id": "p1", "doc_id": "d1", "score": 0.8, "rank": 2, "text": "a"},
    ]
    fused = prrf_fuse([l1, l2], k=60, top_k=2)
    assert fused[0]["passage_id"] == "p2"
    assert fused[1]["passage_id"] == "p1"
    expected_p2 = 1.0 / 62.0 + 2.0 / 61.0
    assert pytest.approx(fused[0]["prrf_score"], abs=1e-5) == expected_p2


def test_schema_compatibility_both_baselines() -> None:
    ret = _DummyRetriever()
    rr = _DummyReranker()

    # LLM4CS-RAR
    rar_cfg = LLM4CSRARConfig(aggregation="mean", coarse_k=3, top_k=2)
    cq, d_p, r_p, _, _ = retrieve_rar_for_task(
        samples=[{"rewrite": "q1", "response": "resp1"}, {"rewrite": "q2", "response": "resp2"}],
        fallback_query="q0",
        retriever=ret,
        reranker=rr,
        config=rar_cfg,
    )
    q_rec = QueryRecord(task_id="t1", domain="govt", query=cq, method="llm4cs_rar_mean").to_dict()
    r_rec = RetrievedRecord(
        task_id="t1", domain="govt", query=cq, retriever_name="rar", retrieved_passages=r_p or d_p
    ).to_dict()
    ok_q, err_q = validate_records([q_rec], "queries")
    ok_r, err_r = validate_records([r_rec], "retrieved")
    assert ok_q, err_q
    assert ok_r, err_r

    # ICR
    icr_cfg = ICRConfig(coarse_k=3, top_k=2, prrf_k=60)
    fq, d_p2, r_p2, _, _ = retrieve_icr_for_task(
        rewrites=["step 1 query", "step 2 final query"],
        fallback_query="q0",
        retriever=ret,
        reranker=rr,
        config=icr_cfg,
    )
    q_rec2 = QueryRecord(task_id="t1", domain="govt", query=fq, method="icr_prrf").to_dict()
    r_rec2 = RetrievedRecord(
        task_id="t1", domain="govt", query=fq, retriever_name="icr", retrieved_passages=r_p2 or d_p2
    ).to_dict()
    ok_q2, err_q2 = validate_records([q_rec2], "queries")
    ok_r2, err_r2 = validate_records([r_rec2], "retrieved")
    assert ok_q2, err_q2
    assert ok_r2, err_r2


def test_chiq_ad_parsing_and_pipeline() -> None:
    enh = parse_enhancement_output(
        '<think>check</think>{"topic_switch": false, "enhanced_history": "Mona Lisa by da Vinci.", "disambiguation": "he = Leonardo da Vinci"}'
    )
    assert enh.parse_ok is True
    assert enh.topic_switch is False
    assert "Leonardo da Vinci" in enh.disambiguation

    enh_ts = parse_enhancement_output(
        '{"topic_switch": true, "enhanced_history": "stale", "disambiguation": "stale"}'
    )
    assert enh_ts.topic_switch is True
    assert enh_ts.enhanced_history == ""
    assert enh_ts.disambiguation == ""

    assert parse_chiq_rewrite('Rewritten Query: "When was Leonardo da Vinci born?"', "fb") == (
        "When was Leonardo da Vinci born?"
    )

    client = _DummyClient(
        [
            '{"topic_switch": false, "enhanced_history": "Mona Lisa by Leonardo da Vinci.", "disambiguation": "he = Leonardo da Vinci"}',
            "When was Leonardo da Vinci born?",
        ]
    )
    task = {
        "task_id": "t1",
        "domain": "clapnq",
        "history": [
            {"role": "user", "text": "Who painted the Mona Lisa?"},
            {"role": "assistant", "text": "Leonardo da Vinci."},
        ],
        "current_query": "When was he born?",
    }
    res = run_chiq_ad(client=client, task=task, config=CHIQConfig())
    assert res.query == "When was Leonardo da Vinci born?"
    assert res.enhancement.parse_ok is True

    ret = _DummyRetriever()
    rr = _DummyReranker()
    d_p, r_p, _, _ = retrieve_chiq_for_task(res.query, ret, rr, CHIQConfig(coarse_k=3, top_k=2))
    ok_r, err_r = validate_records(
        [
            RetrievedRecord(
                task_id="t1", domain="clapnq", query=res.query, retriever_name="chiq", retrieved_passages=r_p or d_p
            ).to_dict()
        ],
        "retrieved",
    )
    assert ok_r, err_r
