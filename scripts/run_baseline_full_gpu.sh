#!/usr/bin/env bash
set -euo pipefail

# Prepare .venv, data/processed, and the vLLM service per docs/EXPERIMENTS.md.
# Run from the project root. Set USE_JUDGE=1 to add DeepSeek scoring.

PYTHON="${PYTHON:-.venv/bin/python}"
DATA_ROOT="data/processed"
OUT_DIR="${OUT_DIR:-results/full}"
VLLM_URL="${VLLM_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-qwen3-8b}"
EMBED_MODEL="${EMBED_MODEL:-BAAI/bge-large-en-v1.5}"
USE_JUDGE="${USE_JUDGE:-0}"
EMBED_TAG=bge_large
INDEX_DIR=indexes/bge_large_en_v15
if [[ "$EMBED_MODEL" != BAAI/bge-large-en-v1.5 ]]; then
  # Include the full model identifier so local paths and Hub models cannot share a cache.
  model_hash=$(printf '%s' "$EMBED_MODEL" | sha256sum)
  EMBED_TAG="dense_${model_hash:0:16}"
  INDEX_DIR="indexes/$EMBED_TAG"
fi
MODEL_TAG="${LLM_MODEL//\//_}"
GENERATION_ARGS=()
case "$LLM_MODEL" in
  qwen3-8b) GENERATION_ARGS+=(--disable-thinking) ;;
  Qwen/Qwen2.5-7B-Instruct) MODEL_TAG=qwen7b ;;
esac
RUN_NAME="baseline_bge_${MODEL_TAG}"
if [[ "$EMBED_TAG" != bge_large ]]; then
  RUN_NAME="baseline_${EMBED_TAG}_${MODEL_TAG}"
fi
ANSWERS="$OUT_DIR/answers_${RUN_NAME/baseline_bge_/baseline_}.jsonl"
RETRIEVED="$OUT_DIR/retrieved_${EMBED_TAG}_current_top5.jsonl"

if [[ -s "$ANSWERS" && ! -f "$ANSWERS.run.json" ]]; then
  echo "Existing answers have no run metadata: $ANSWERS. Set OUT_DIR to a new experiment directory." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "=== [1/5] Build baseline current_turn queries across all 4 domains (842 turns) ==="
"$PYTHON" -m src.query_builder.run_build_queries \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --method current_turn \
  --output "$OUT_DIR/queries_current_turn.jsonl"

echo "=== [2/5] Build or load FAISS indexes for $EMBED_MODEL & retrieve Top-5 ==="
"$PYTHON" -m src.retriever.run_retrieve \
  --retriever dense \
  --model-name "$EMBED_MODEL" \
  --data-root "$DATA_ROOT" \
  --index-dir "$INDEX_DIR" \
  --queries "$OUT_DIR/queries_current_turn.jsonl" \
  --top-k 5 \
  --batch-size 128 \
  --output "$RETRIEVED"

echo "=== [3/5] Generate grounded RAG answers with local open-weight vLLM ($LLM_MODEL) ==="
"$PYTHON" -m src.generator.run_generate \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --retrieved "$RETRIEVED" \
  --provider vllm \
  --base-url "$VLLM_URL" \
  --model "$LLM_MODEL" \
  --max-tokens 512 \
  "${GENERATION_ARGS[@]}" \
  --max-passages 5 \
  --max-history-messages 6 \
  --output "$ANSWERS" \
  --resume

echo "=== [4/5] Offline evaluation (Retrieval + F1/ROUGE-L + Latency/Tokens, zero API cost) ==="
EVAL_ARGS=(
  --run-name "$RUN_NAME"
  --conversations "$DATA_ROOT/all/conversations.jsonl"
  --qrels "$DATA_ROOT/all/qrels.json"
  --qrels-doc "$DATA_ROOT/all/qrels_doc.json"
  --retrieved "$RETRIEVED"
  --answers "$ANSWERS"
)
"$PYTHON" -m src.evaluator.run_eval "${EVAL_ARGS[@]}" \
  --output "$OUT_DIR/eval_${RUN_NAME}_offline.json"

if [[ "$USE_JUDGE" == 1 ]]; then
  echo "=== [5/5] Score answers with DeepSeek ==="
  "$PYTHON" -m src.evaluator.run_eval "${EVAL_ARGS[@]}" \
    --use-judge --judge-provider deepseek --judge-model deepseek-flash \
    --judge-cache results/cache/llm_judge_cache.json \
    --output "$OUT_DIR/eval_${RUN_NAME}.json" \
    --details-output "$OUT_DIR/details_${RUN_NAME}.jsonl"
fi
