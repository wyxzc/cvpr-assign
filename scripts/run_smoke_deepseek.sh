#!/usr/bin/env bash
set -euo pipefail

# End-to-end local smoke test using DeepSeek API (reads key from private.py or DEEPSEEK_API_KEY)
# Dataset: data/processed/smoke_govt (2 multi-turn conversations, 14 turns, 2,020 passages)
# Runs 2 methods (current_turn baseline vs. llm_rewrite) -> BM25 -> DeepSeek generation -> Unified Eval + LLM-Judge -> Comparison table

PYTHON="${PYTHON:-.venv/bin/python}"
DATA_DIR="data/processed/smoke_govt"
OUT_DIR="results/smoke_deepseek"
INDEX_DIR="indexes/bm25_smoke_govt"
LIMIT="${LIMIT:-6}"   # Default 6 turns (1 complete multi-turn conversation) to keep smoke-test token usage tiny!

mkdir -p "$OUT_DIR"

echo "=== [1/5] Query Construction (current_turn & llm_rewrite) ==="
"$PYTHON" -m src.query_builder.run_build_queries \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --method current_turn \
  --limit "$LIMIT" \
  --output "$OUT_DIR/queries_current_turn.jsonl"

"$PYTHON" -m src.query_builder.run_build_queries \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --method llm_rewrite \
  --provider deepseek --model deepseek-chat \
  --limit "$LIMIT" \
  --output "$OUT_DIR/queries_llm_rewrite.jsonl"

echo "=== [2/5] Validate Query Contracts ==="
"$PYTHON" -m src.schemas --type queries --path "$OUT_DIR/queries_current_turn.jsonl"
"$PYTHON" -m src.schemas --type queries --path "$OUT_DIR/queries_llm_rewrite.jsonl"

echo "=== [3/5] Retrieval (BM25 Top-5) ==="
"$PYTHON" -m src.retriever.run_retrieve \
  --retriever bm25 \
  --corpus-path "$DATA_DIR/corpus_passages.jsonl" \
  --index-dir "$INDEX_DIR" \
  --queries "$OUT_DIR/queries_current_turn.jsonl" \
  --top-k 5 \
  --output "$OUT_DIR/retrieved_bm25_current.jsonl"

"$PYTHON" -m src.retriever.run_retrieve \
  --retriever bm25 \
  --corpus-path "$DATA_DIR/corpus_passages.jsonl" \
  --index-dir "$INDEX_DIR" \
  --queries "$OUT_DIR/queries_llm_rewrite.jsonl" \
  --top-k 5 \
  --output "$OUT_DIR/retrieved_bm25_rewrite.jsonl"

echo "=== [4/5] Generation (DeepSeek API) ==="
"$PYTHON" -m src.generator.run_generate \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --retrieved "$OUT_DIR/retrieved_bm25_current.jsonl" \
  --provider deepseek --model deepseek-chat \
  --output "$OUT_DIR/answers_bm25_current.jsonl"

"$PYTHON" -m src.generator.run_generate \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --retrieved "$OUT_DIR/retrieved_bm25_rewrite.jsonl" \
  --provider deepseek --model deepseek-chat \
  --output "$OUT_DIR/answers_bm25_rewrite.jsonl"

echo "=== [5/5] Unified Evaluation (Retrieval + Lexical + DeepSeek Judge + Efficiency) ==="
"$PYTHON" -m src.evaluator.run_eval \
  --run-name smoke_bm25_current \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --qrels "$DATA_DIR/qrels.json" \
  --qrels-doc "$DATA_DIR/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_bm25_current.jsonl" \
  --answers "$OUT_DIR/answers_bm25_current.jsonl" \
  --use-judge --judge-provider deepseek --judge-model deepseek-chat \
  --output "$OUT_DIR/eval_smoke_bm25_current.json" \
  --details-output "$OUT_DIR/details_smoke_bm25_current.jsonl"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name smoke_bm25_rewrite \
  --conversations "$DATA_DIR/conversations.jsonl" \
  --qrels "$DATA_DIR/qrels.json" \
  --qrels-doc "$DATA_DIR/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_bm25_rewrite.jsonl" \
  --answers "$OUT_DIR/answers_bm25_rewrite.jsonl" \
  --use-judge --judge-provider deepseek --judge-model deepseek-chat \
  --output "$OUT_DIR/eval_smoke_bm25_rewrite.json" \
  --details-output "$OUT_DIR/details_smoke_bm25_rewrite.jsonl"

"$PYTHON" -m src.evaluator.compare_runs \
  --reports "$OUT_DIR/eval_smoke_bm25_current.json" "$OUT_DIR/eval_smoke_bm25_rewrite.json" \
  --out-md "$OUT_DIR/comparison.md" \
  --out-csv "$OUT_DIR/comparison.csv"

echo "=== Smoke test complete! Reports saved under $OUT_DIR ==="
