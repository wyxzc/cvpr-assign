"""Unit tests for schemas, metrics, prompts, chunking, BM25 retrieval, and MTRAG data helpers."""

from __future__ import annotations

import math
from pathlib import Path

from src.data.prepare_mtrag import infer_domain_from_collection, passage_id_to_doc_id
from src.evaluator.compare_runs import format_markdown
from src.evaluator.metrics import (
    best_lexical_scores,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    rouge_l_f1,
    token_f1,
)
from src.generator.prompts import build_rag_messages
from src.io_utils import write_jsonl
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.chunking import chunk_text_words
from src.schemas import normalize_query_record, validate_records


def test_passage_id_to_doc_id():
    assert passage_id_to_doc_id("45cbe52725a3cd97-2-2092") == "45cbe52725a3cd97"
    assert passage_id_to_doc_id("ibmcld_00422-0-387") == "ibmcld_00422"
    assert passage_id_to_doc_id("10171-0-2129") == "10171"
    assert passage_id_to_doc_id("837799097_6931-7548-0-617") == "837799097_6931-7548"


def test_infer_domain():
    assert infer_domain_from_collection("mt-rag-clapnq-elser-512-100-20240503") == "clapnq"
    assert infer_domain_from_collection("mt-rag-ibmcloud-elser-512-100-20240502") == "cloud"
    assert infer_domain_from_collection("mt-rag-fiqa-beir-elser-512-100-20240501") == "fiqa"
    assert infer_domain_from_collection("mt-rag-govt-elser-512-100-20240611") == "govt"


def test_retrieval_metrics():
    rel = {"p2": 1, "p4": 1}
    retrieved = ["p1", "p2", "p3", "p4", "p5"]
    assert math.isclose(recall_at_k(retrieved, rel, 1), 0.0)
    assert math.isclose(recall_at_k(retrieved, rel, 2), 0.5)
    assert math.isclose(recall_at_k(retrieved, rel, 5), 1.0)
    assert math.isclose(hit_at_k(retrieved, rel, 1), 0.0)
    assert math.isclose(hit_at_k(retrieved, rel, 2), 1.0)
    assert math.isclose(mrr_at_k(retrieved, rel, 5), 0.5)

    # Ideal DCG@5 for two binary positives = 1/log2(2) + 1/log2(3)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    assert math.isclose(ndcg_at_k(retrieved, rel, 5), dcg / idcg, rel_tol=1e-6)


def test_lexical_metrics():
    assert math.isclose(token_f1("The quick brown fox", "quick brown fox"), 1.0)
    assert math.isclose(
        rouge_l_f1("cat dog bird fish", "cat bird fish"),
        2 * (3 / 4) * (3 / 3) / (3 / 4 + 1.0),
    )
    m = best_lexical_scores("Paris is in France", ["Paris is the capital of France"])
    assert 0.5 < m["f1"] <= 1.0
    assert 0.5 < m["rouge_l"] <= 1.0


def test_chunking_and_bm25(tmp_path: Path):
    chunks = chunk_text_words(" ".join(f"w{i}" for i in range(10)), chunk_size=4, chunk_overlap=1)
    assert len(chunks) == 3
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1] == "w3 w4 w5 w6"

    corpus_path = tmp_path / "corpus.jsonl"
    write_jsonl(
        corpus_path,
        [
            {"passage_id": "d1-0-10", "doc_id": "d1", "title": "Earthquake Safety", "text": "Store a three-day emergency water and food supply."},
            {"passage_id": "d2-0-10", "doc_id": "d2", "title": "Tax Filing", "text": "File federal income tax returns before April 15."},
        ],
    )
    ret = BM25Retriever()
    ret.build_index(corpus_path)
    idx_dir = tmp_path / "idx"
    ret.save_index(idx_dir)

    ret2 = BM25Retriever()
    ret2.load_index(idx_dir)
    hits = ret2.retrieve("emergency water supply for earthquakes", top_k=2)
    assert hits[0]["passage_id"] == "d1-0-10"
    assert hits[0]["doc_id"] == "d1"


def test_schema_validation_and_alias():
    rec = normalize_query_record({"task_id": "c1<::>1", "rewritten_query": "What is RAG?"})
    assert rec["query"] == "What is RAG?"
    ok, errs = validate_records([rec], "queries", expected_task_ids={"c1<::>1"})
    assert ok and not errs

    ok_bad, errs_bad = validate_records([{"task_id": "c1<::>1"}], "queries")
    assert not ok_bad and errs_bad


def test_prompts_and_compare_runs():
    task = {
        "task_id": "c1<::>2",
        "history": [{"role": "user", "text": "Who is Alan Turing?"}, {"role": "assistant", "text": "A computer scientist."}],
        "current_query": "When was he born?",
    }
    passages = [{"passage_id": "p1", "title": "Alan Turing", "text": "Born in 1912."}]
    msgs, pids = build_rag_messages(task, passages, max_passages=5, max_history_messages=4)
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert "Born in 1912." in msgs[-1]["content"]
    assert pids == ["p1"]

    md = format_markdown([{"run_name": "baseline", "num_tasks": 10, "recall@5": 0.75, "total_latency_ms": 123.4}])
    assert "| baseline | 10 |" in md
    assert "0.7500" in md
