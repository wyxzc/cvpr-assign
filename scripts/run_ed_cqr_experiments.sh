#!/usr/bin/env bash
set -euo pipefail

# Training-Free ED-CQR + BGE-Reranker-v2-m3 full retrieval experiment & ablation suite on MT-RAG.
# Assumes vLLM serving `qwen3-8b` is running on http://127.0.0.1:8000/v1.

PYTHON="${PYTHON:-.venv/bin/python}"
GPU_ID="${GPU_ID:-3}"
DATA_ROOT="data/processed"
INDEX_DIR="indexes/bge_large_en_v15"
EMBED_MODEL="${EMBED_MODEL:-/home/yuxin/.cache/modelscope/hub/models/BAAI/bge-large-en-v1.5}"
RERANK_MODEL="${RERANK_MODEL:-/mnt/conda/yuxin/model/bge-reranker-v2-m3}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1}"
LLM_MODEL="${LLM_MODEL:-qwen3-8b}"
OUT_DIR="${OUT_DIR:-results/ed_cqr}"

mkdir -p "$OUT_DIR"

echo "=== [1/6] Fair Baseline: current_turn + BGE-large (Top-30) + BGE-reranker-v2-m3 (Top-5) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.retriever.run_retrieve \
  --retriever dense --model-name "$EMBED_MODEL" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" \
  --queries results/full/queries_current_turn.jsonl \
  --reranker-model "$RERANK_MODEL" --coarse-top-k 30 --top-k 5 \
  --output "$OUT_DIR/retrieved_current_rerank_top5.jsonl"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name current_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_current_rerank_top5.jsonl" \
  --output "$OUT_DIR/eval_current_bge_rerank.json"

echo "=== [2/6] Fair Baseline: llm_rewrite (qwen3-8b) + BGE-large (Top-30) + BGE-reranker-v2-m3 (Top-5) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.retriever.run_retrieve \
  --retriever dense --model-name "$EMBED_MODEL" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" \
  --queries results/full/queries_llm_rewrite.jsonl \
  --reranker-model "$RERANK_MODEL" --coarse-top-k 30 --top-k 5 \
  --output "$OUT_DIR/retrieved_llm_rewrite_rerank_top5.jsonl"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name llm_rewrite_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_llm_rewrite_rerank_top5.jsonl" \
  --output "$OUT_DIR/eval_llm_rewrite_bge_rerank.json"

echo "=== [3/6] Fair Reference: official_rewrite + BGE-large (Top-30) + BGE-reranker-v2-m3 (Top-5) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.retriever.run_retrieve \
  --retriever dense --model-name "$EMBED_MODEL" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" \
  --queries results/full/queries_official_rewrite.jsonl \
  --reranker-model "$RERANK_MODEL" --coarse-top-k 30 --top-k 5 \
  --output "$OUT_DIR/retrieved_official_rewrite_rerank_top5.jsonl"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name official_rewrite_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_official_rewrite_rerank_top5.jsonl" \
  --output "$OUT_DIR/eval_official_rewrite_bge_rerank.json"

echo "=== [4/6] ED-CQR Full (Memory + Confidence Gate + Dual-Stage Thresholded Contrastive + Reranker) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.query_builder.run_ed_cqr \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" \
  --reranker-model "$RERANK_MODEL" --coarse-k 100 --rerank-k 30 --top-k 5 --workers 6 \
  --method-name ed_cqr_full \
  --queries-output "$OUT_DIR/queries_ed_cqr_full.jsonl" \
  --retrieved-output "$OUT_DIR/retrieved_ed_cqr_full_top5.jsonl" \
  --stats-output "$OUT_DIR/stats_ed_cqr_full.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name ed_cqr_full_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_ed_cqr_full_top5.jsonl" \
  --output "$OUT_DIR/eval_ed_cqr_full_bge_rerank.json"

echo "=== [5/6] Ablation A: ED-CQR w/o Negative Differential Scoring (Evidence Memory + Routing + Reranker only) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.query_builder.run_ed_cqr \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" \
  --reranker-model "$RERANK_MODEL" --coarse-k 100 --rerank-k 30 --top-k 5 --workers 6 \
  --negative-stage none --method-name ed_cqr_no_neg \
  --queries-output "$OUT_DIR/queries_ed_cqr_no_neg.jsonl" \
  --retrieved-output "$OUT_DIR/retrieved_ed_cqr_no_neg_top5.jsonl" \
  --stats-output "$OUT_DIR/stats_ed_cqr_no_neg.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name ed_cqr_no_neg_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_ed_cqr_no_neg_top5.jsonl" \
  --output "$OUT_DIR/eval_ed_cqr_no_neg_bge_rerank.json"

echo "=== [6/6] Ablation B: ED-CQR w/o Evidence Memory (Routing + Dual-Stage Contrastive + Reranker only) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m src.query_builder.run_ed_cqr \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" \
  --reranker-model "$RERANK_MODEL" --coarse-k 100 --rerank-k 30 --top-k 5 --workers 6 \
  --disable-evidence-memory --method-name ed_cqr_no_mem \
  --queries-output "$OUT_DIR/queries_ed_cqr_no_mem.jsonl" \
  --retrieved-output "$OUT_DIR/retrieved_ed_cqr_no_mem_top5.jsonl" \
  --stats-output "$OUT_DIR/stats_ed_cqr_no_mem.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name ed_cqr_no_mem_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$OUT_DIR/retrieved_ed_cqr_no_mem_top5.jsonl" \
  --output "$OUT_DIR/eval_ed_cqr_no_mem_bge_rerank.json"

echo "=== Done! Compare all runs with src.evaluator.compare_runs ==="
"$PYTHON" -m src.evaluator.compare_runs \
  --reports \
    results/full/eval_baseline_bge_qwen3-8b_offline.json \
    results/full/eval_llm_rewrite_bge_qwen3-8b_offline.json \
    results/full/eval_official_rewrite_bge_qwen3-8b_offline.json \
    "$OUT_DIR/eval_current_bge_rerank.json" \
    "$OUT_DIR/eval_official_rewrite_bge_rerank.json" \
    "$OUT_DIR/eval_llm_rewrite_bge_rerank.json" \
    "$OUT_DIR/eval_ed_cqr_no_mem_bge_rerank.json" \
    "$OUT_DIR/eval_ed_cqr_no_neg_bge_rerank.json" \
    "$OUT_DIR/eval_ed_cqr_full_bge_rerank.json" \
  --out-md "$OUT_DIR/comparison_retrieval.md" \
  --out-csv "$OUT_DIR/comparison_retrieval.csv"
