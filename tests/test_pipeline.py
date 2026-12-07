"""Unit tests for schemas, chunking, retrieval, prompts, metrics, and comparison utilities."""

from __future__ import annotations

import math
from pathlib import Path

from src.data.prepare_mtrag import passage_id_to_doc_id
from src.evaluator.compare_runs import format_markdown
from src.evaluator.llm_judge import _parse_judge_json
from src.evaluator.metrics import (
    best_lexical_scores,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    rouge_l_f1,
    token_f1,
)
from src.generator.prompts import build_rag_messages
from src.io_utils import write_jsonl
from src.query_builder.methods import CurrentTurnQueryBuilder, HistoryConcatQueryBuilder
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.chunking import chunk_text_words
from src.schemas import normalize_query_record, validate_records


def test_passage_id_to_doc_id() -> None:
    assert passage_id_to_doc_id("45cbe52725a3cd97-2-2092") == "45cbe52725a3cd97"
    assert passage_id_to_doc_id("ibmcld_00422-0-387") == "ibmcld_00422"
    assert passage_id_to_doc_id("10171-0-2129") == "10171"
    assert passage_id_to_doc_id("837799097_6931-7548-0-617") == "837799097_6931-7548"


def test_chunk_text_words() -> None:
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text_words(text, chunk_size=4, chunk_overlap=1)
    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_schema_validation_and_alias() -> None:
    q = normalize_query_record({"task_id": "t1", "domain": "govt", "rewritten_query": "hello"})
    assert q["query"] == "hello"
    ok, errs = validate_records([q], "queries", expected_task_ids={"t1"})
    assert ok and not errs

    ok_bad, errs_bad = validate_records([{"task_id": "t1"}], "queries")
    assert not ok_bad and errs_bad


def test_query_builders() -> None:
    task = {
        "task_id": "c1<::>2",
        "domain": "govt",
        "history": [
            {"role": "user", "text": "What is physical activity?"},
            {"role": "assistant", "text": "Movement that uses energy."},
        ],
        "current_query": "How much do kids need?",
    }
    q_cur = CurrentTurnQueryBuilder().build(task)
    assert q_cur.query == "How much do kids need?"

    q_cat = HistoryConcatQueryBuilder(max_history_turns=2, user_only=True).build(task)
    assert "What is physical activity?" in q_cat.query
    assert "How much do kids need?" in q_cat.query
    assert "Movement that uses energy." not in q_cat.query


def test_bm25_build_save_load_retrieve(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    write_jsonl(
        corpus_path,
        [
            {"passage_id": "p1", "doc_id": "d1", "title": "Kids Activity", "text": "Children need one hour of physical activity every day."},
            {"passage_id": "p2", "doc_id": "d2", "title": "Earthquakes", "text": "Store three days of water and emergency supplies for earthquakes."},
            {"passage_id": "p3", "doc_id": "d3", "title": "Taxes", "text": "Federal income tax returns are due in April."},
        ],
    )
    ret = BM25Retriever()
    ret.build_index(corpus_path)
    idx_dir = tmp_path / "idx"
    ret.save_index(idx_dir)

    ret2 = BM25Retriever()
    ret2.load_index(idx_dir)
    hits = ret2.retrieve("emergency water supplies earthquakes", top_k=2)
    assert len(hits) == 2
    assert hits[0]["passage_id"] == "p2"


def test_rag_prompt_builder() -> None:
    task = {
        "history": [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello"}],
        "current_query": "How much water?",
    }
    passages = [{"passage_id": "p1", "title": "Water", "text": "Store one gallon per day."}]
    msgs, used = build_rag_messages(task, passages, max_passages=5, max_history_messages=4)
    assert msgs[0]["role"] == "system"
    assert len(msgs) == 4  # system + 2 history + final user
    assert used == ["p1"]
    assert "Store one gallon per day." in msgs[-1]["content"]


def test_ir_and_lexical_metrics() -> None:
    rel = {"p2": 1, "p4": 1}
    preds = ["p1", "p2", "p3", "p4", "p5"]
    assert recall_at_k(preds, rel, 1) == 0.0
    assert recall_at_k(preds, rel, 2) == 0.5
    assert recall_at_k(preds, rel, 5) == 1.0
    assert mrr_at_k(preds, rel, 5) == 0.5
    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert abs(ndcg_at_k(preds, rel, 5) - (expected_dcg / expected_idcg)) < 1e-6

    # SQuAD normalization strips article "a": ["one","hour","day"] vs ["one","hour","per","day"] -> F1 = 6/7
    assert abs(token_f1("one hour a day", "one hour per day") - (6.0 / 7.0)) < 1e-6
    assert rouge_l_f1("the quick brown fox", "quick brown fox") == 1.0
    scores = best_lexical_scores("yes one hour", ["no", "yes, one hour!"])
    assert scores["exact_match"] == 1.0


def test_judge_json_parser_and_markdown_table() -> None:
    parsed = _parse_judge_json('```json\n{"correctness": 4, "faithfulness": 5, "reason": "Grounded."}\n```')
    assert parsed["correctness"] == 4
    assert parsed["faithfulness"] == 5

    fallback = _parse_judge_json("not json")
    assert fallback["correctness"] == 1

    md = format_markdown([{"run_name": "base", "num_tasks": 10, "recall@5": 0.5}])
    assert "| base | 10 |" in md


def test_run_pipeline_passes_disable_thinking(tmp_path: Path, monkeypatch) -> None:
    import sys

    from src import run_pipeline

    cfg_path = tmp_path / "cfg.yaml"
    out_dir = tmp_path / "out"
    cfg_path.write_text(
        "\n".join(
            [
                "run_name: test_qwen3",
                f"output_dir: {out_dir}",
                "data:",
                "  conversations: conv.jsonl",
                "  qrels: qrels.json",
                "generator:",
                "  provider: vllm",
                "  model: qwen3-8b",
                "  disable_thinking: true",
                "evaluator:",
                "  use_judge: false",
            ]
        ),
        encoding="utf-8",
    )

    calls = []

    def fake_run_module(module: str, cli_args: list[str]) -> None:
        calls.append((module, cli_args))

    monkeypatch.setattr(run_pipeline, "_run_module", fake_run_module)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline", "--config", str(cfg_path), "--retrieved-override", "ret.jsonl"],
    )

    run_pipeline.main()

    gen_calls = [args for mod, args in calls if mod == "src.generator.run_generate"]
    assert len(gen_calls) == 1
    assert "--disable-thinking" in gen_calls[0]
    assert "--model" in gen_calls[0] and "qwen3-8b" in gen_calls[0]
