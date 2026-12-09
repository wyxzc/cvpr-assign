#!/usr/bin/env bash
set -euo pipefail

# One-click reproduction script for LLM4CS-RAR and ICR baselines on MT-RAG
# under the exact same dataset, LLM (Qwen3-8B via vLLM), dense index (BGE-large-en-v1.5),
# and cross-encoder reranker (BGE-reranker-v2-m3) settings as the main project.
#
# Assumes local vLLM serving `qwen3-8b` is running on http://127.0.0.1:8000/v1.

PYTHON="${PYTHON:-.venv/bin/python}"
GPU_ID="${GPU_ID:-3}"
DATA_ROOT="${DATA_ROOT:-data/processed}"
INDEX_DIR="${INDEX_DIR:-indexes/bge_large_en_v15}"
EMBED_MODEL="${EMBED_MODEL:-/home/yuxin/.cache/modelscope/hub/models/BAAI/bge-large-en-v1.5}"
RERANK_MODEL="${RERANK_MODEL:-/mnt/conda/yuxin/model/bge-reranker-v2-m3}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1}"
LLM_MODEL="${LLM_MODEL:-qwen3-8b}"
WORKERS="${WORKERS:-8}"

RAR_DIR="baselines/llm4cs_rar/results"
ICR_DIR="baselines/icr/results"
CHIQ_DIR="baselines/chiq/results"
OUT_DIR="baselines/results"
mkdir -p "$RAR_DIR" "$ICR_DIR" "$CHIQ_DIR" "$OUT_DIR"

echo "=== [1/4] LLM4CS-RAR (CoT + RAR, N=5, T=0.7, Mean Aggregation) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m baselines.llm4cs_rar.run \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --reranker-model "$RERANK_MODEL" --coarse-k 30 --top-k 5 \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" \
  --n-samples 5 --temperature 0.7 --aggregation mean --workers "$WORKERS" \
  --queries-output "$RAR_DIR/queries_llm4cs_rar.jsonl" \
  --dense-output "$RAR_DIR/retrieved_llm4cs_rar_mean_dense_top5.jsonl" \
  --rerank-output "$RAR_DIR/retrieved_llm4cs_rar_mean_bge_rerank_top5.jsonl" \
  --stats-output "$RAR_DIR/stats_llm4cs_rar_mean.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name llm4cs_rar_mean_bge \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$RAR_DIR/retrieved_llm4cs_rar_mean_dense_top5.jsonl" \
  --output "$RAR_DIR/eval_llm4cs_rar_mean_dense.json"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name llm4cs_rar_mean_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$RAR_DIR/retrieved_llm4cs_rar_mean_bge_rerank_top5.jsonl" \
  --output "$RAR_DIR/eval_llm4cs_rar_mean_bge_rerank.json"

"$PYTHON" -m src.evaluator.pilot_study \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$RAR_DIR/retrieved_llm4cs_rar_mean_bge_rerank_top5.jsonl" \
  --queries "$RAR_DIR/queries_llm4cs_rar.jsonl" \
  --data-root "$DATA_ROOT" \
  --output "$RAR_DIR/pilot_llm4cs_rar_mean_bge_rerank.json"

echo "=== [2/4] LLM4CS-RAR Aggregation Variants (MaxProb & SC, cached replay) ==="
for AGG in maxprob sc; do
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m baselines.llm4cs_rar.run \
    --conversations "$DATA_ROOT/all/conversations.jsonl" \
    --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
    --reranker-model "$RERANK_MODEL" --coarse-k 30 --top-k 5 \
    --reuse-queries "$RAR_DIR/queries_llm4cs_rar.jsonl" \
    --aggregation "$AGG" \
    --queries-output "$RAR_DIR/queries_llm4cs_rar_${AGG}.jsonl" \
    --dense-output "$RAR_DIR/retrieved_llm4cs_rar_${AGG}_dense_top5.jsonl" \
    --rerank-output "$RAR_DIR/retrieved_llm4cs_rar_${AGG}_bge_rerank_top5.jsonl" \
    --stats-output "$RAR_DIR/stats_llm4cs_rar_${AGG}.json"

  "$PYTHON" -m src.evaluator.run_eval \
    --run-name "llm4cs_rar_${AGG}_bge" \
    --conversations "$DATA_ROOT/all/conversations.jsonl" \
    --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
    --retrieved "$RAR_DIR/retrieved_llm4cs_rar_${AGG}_dense_top5.jsonl" \
    --output "$RAR_DIR/eval_llm4cs_rar_${AGG}_dense.json"

  "$PYTHON" -m src.evaluator.run_eval \
    --run-name "llm4cs_rar_${AGG}_bge_rerank" \
    --conversations "$DATA_ROOT/all/conversations.jsonl" \
    --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
    --retrieved "$RAR_DIR/retrieved_llm4cs_rar_${AGG}_bge_rerank_top5.jsonl" \
    --output "$RAR_DIR/eval_llm4cs_rar_${AGG}_bge_rerank.json"
done

echo "=== [3/4] ICR (Iterative Clarification & Rewriting + PRRF, max_iters=3, k=60) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m baselines.icr.run \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --reranker-model "$RERANK_MODEL" --max-iters 3 --prrf-k 60 --pool-k 100 --coarse-k 30 --top-k 5 \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" --workers "$WORKERS" \
  --queries-output "$ICR_DIR/queries_icr.jsonl" \
  --dense-output "$ICR_DIR/retrieved_icr_prrf_dense_top5.jsonl" \
  --rerank-output "$ICR_DIR/retrieved_icr_prrf_bge_rerank_top5.jsonl" \
  --stats-output "$ICR_DIR/stats_icr_prrf.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name icr_prrf_bge \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$ICR_DIR/retrieved_icr_prrf_dense_top5.jsonl" \
  --output "$ICR_DIR/eval_icr_prrf_dense.json"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name icr_prrf_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$ICR_DIR/retrieved_icr_prrf_bge_rerank_top5.jsonl" \
  --output "$ICR_DIR/eval_icr_prrf_bge_rerank.json"

"$PYTHON" -m src.evaluator.pilot_study \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$ICR_DIR/retrieved_icr_prrf_bge_rerank_top5.jsonl" \
  --queries "$ICR_DIR/queries_icr.jsonl" \
  --data-root "$DATA_ROOT" \
  --output "$ICR_DIR/pilot_icr_prrf_bge_rerank.json"

echo "=== [3b/4] ICR Ablation: Final Rewrite Only (w/o PRRF, cached replay) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m baselines.icr.run \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --reranker-model "$RERANK_MODEL" --fusion final_only --coarse-k 30 --top-k 5 \
  --reuse-queries "$ICR_DIR/queries_icr.jsonl" \
  --queries-output "$ICR_DIR/queries_icr_final_only.jsonl" \
  --dense-output "$ICR_DIR/retrieved_icr_final_only_dense_top5.jsonl" \
  --rerank-output "$ICR_DIR/retrieved_icr_final_only_bge_rerank_top5.jsonl" \
  --stats-output "$ICR_DIR/stats_icr_final_only.json"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name icr_final_only_bge \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$ICR_DIR/retrieved_icr_final_only_dense_top5.jsonl" \
  --output "$ICR_DIR/eval_icr_final_only_dense.json"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name icr_final_only_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$ICR_DIR/retrieved_icr_final_only_bge_rerank_top5.jsonl" \
  --output "$ICR_DIR/eval_icr_final_only_bge_rerank.json"

echo "=== [4/5] CHIQ-AD (Contextual History Enhancement -> Ad-hoc Rewriting, EMNLP 2024) ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -m baselines.chiq.run \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --data-root "$DATA_ROOT" --index-dir "$INDEX_DIR" --model-name "$EMBED_MODEL" \
  --reranker-model "$RERANK_MODEL" --coarse-k 30 --top-k 5 \
  --provider vllm --base-url "$VLLM_URL" --model "$LLM_MODEL" --workers "$WORKERS" \
  --queries-output "$CHIQ_DIR/queries_chiq_ad.jsonl" \
  --dense-output "$CHIQ_DIR/retrieved_chiq_ad_dense_top5.jsonl" \
  --rerank-output "$CHIQ_DIR/retrieved_chiq_ad_bge_rerank_top5.jsonl" \
  --stats-output "$CHIQ_DIR/stats_chiq_ad.json" \
  --resume

"$PYTHON" -m src.evaluator.run_eval \
  --run-name chiq_ad_bge \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$CHIQ_DIR/retrieved_chiq_ad_dense_top5.jsonl" \
  --output "$CHIQ_DIR/eval_chiq_ad_dense.json"

"$PYTHON" -m src.evaluator.run_eval \
  --run-name chiq_ad_bge_rerank \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$CHIQ_DIR/retrieved_chiq_ad_bge_rerank_top5.jsonl" \
  --output "$CHIQ_DIR/eval_chiq_ad_bge_rerank.json"

"$PYTHON" -m src.evaluator.pilot_study \
  --conversations "$DATA_ROOT/all/conversations.jsonl" \
  --qrels "$DATA_ROOT/all/qrels.json" --qrels-doc "$DATA_ROOT/all/qrels_doc.json" \
  --retrieved "$CHIQ_DIR/retrieved_chiq_ad_bge_rerank_top5.jsonl" \
  --queries "$CHIQ_DIR/queries_chiq_ad.jsonl" \
  --data-root "$DATA_ROOT" \
  --output "$CHIQ_DIR/pilot_chiq_ad_bge_rerank.json"

echo "=== [5/5] Unified Comparison Table ==="
"$PYTHON" -m src.evaluator.compare_runs \
  --reports \
    results/full/eval_baseline_bge_qwen3-8b_offline.json \
    results/full/eval_official_rewrite_bge_qwen3-8b_offline.json \
    results/full/eval_llm_rewrite_bge_qwen3-8b_offline.json \
    "$CHIQ_DIR/eval_chiq_ad_dense.json" \
    "$ICR_DIR/eval_icr_prrf_dense.json" \
    "$RAR_DIR/eval_llm4cs_rar_mean_dense.json" \
    results/ed_cqr/eval_current_bge_rerank.json \
    results/ed_cqr/eval_official_rewrite_bge_rerank.json \
    results/ed_cqr/eval_llm_rewrite_bge_rerank.json \
    "$CHIQ_DIR/eval_chiq_ad_bge_rerank.json" \
    "$ICR_DIR/eval_icr_prrf_bge_rerank.json" \
    results/ed_cqr/eval_ed_cqr_final_bge_rerank.json \
    "$RAR_DIR/eval_llm4cs_rar_mean_bge_rerank.json" \
  --out-md "$OUT_DIR/comparison_all_retrieval.md" \
  --out-csv "$OUT_DIR/comparison_all_retrieval.csv"
