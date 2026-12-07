"""One-click unified evaluator for retrieval, generation, LLM-as-a-Judge, and efficiency.

Supports:
  - Retrieval-only evaluation (pass `--retrieved` without `--answers` — fast & zero LLM cost!)
  - Full end-to-end evaluation (pass `--retrieved` + `--answers`, with optional `--use-judge`)
  - Passage-level (`qrels.json`) AND Document-level (`qrels_doc.json`, for Chunk Size studies)

Usage:
    # Full evaluation with DeepSeek LLM-as-a-Judge
    python -m src.evaluator.run_eval \
        --run-name smoke_bm25_deepseek \
        --conversations data/processed/smoke_govt/conversations.jsonl \
        --qrels data/processed/smoke_govt/qrels.json \
        --qrels-doc data/processed/smoke_govt/qrels_doc.json \
        --retrieved results/smoke/retrieved_bm25_current.jsonl \
        --answers results/smoke/answers_smoke_deepseek.jsonl \
        --use-judge --judge-provider deepseek --judge-model deepseek-chat \
        --output results/smoke/eval_smoke_bm25_deepseek.json
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from tqdm import tqdm

from src.data.prepare_mtrag import passage_id_to_doc_id
from src.evaluator.llm_judge import LLMJudge
from src.evaluator.metrics import (
    best_lexical_scores,
    deduplicate_ordered,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    summarize_numbers,
)
from src.io_utils import read_json, read_jsonl, write_json, write_jsonl


def _mean(xs: Sequence[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def _aggregate_subset(
    per_task: List[Dict[str, Any]], ks: Sequence[int]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"num_tasks": len(per_task)}

    ret_rows = [r["retrieval"] for r in per_task if r.get("retrieval") is not None]
    if ret_rows:
        ret_agg: Dict[str, float] = {"num_qrel_tasks": len(ret_rows)}
        for k in ks:
            ret_agg[f"recall@{k}"] = _mean([r[f"recall@{k}"] for r in ret_rows])
            ret_agg[f"hit@{k}"] = _mean([r[f"hit@{k}"] for r in ret_rows])
            ret_agg[f"mrr@{k}"] = _mean([r[f"mrr@{k}"] for r in ret_rows])
            ret_agg[f"ndcg@{k}"] = _mean([r[f"ndcg@{k}"] for r in ret_rows])
        out["retrieval"] = ret_agg

    doc_rows = [r["doc_retrieval"] for r in per_task if r.get("doc_retrieval") is not None]
    if doc_rows:
        doc_agg: Dict[str, float] = {"num_qrel_tasks": len(doc_rows)}
        for k in ks:
            doc_agg[f"doc_recall@{k}"] = _mean([r[f"doc_recall@{k}"] for r in doc_rows])
            doc_agg[f"doc_mrr@{k}"] = _mean([r[f"doc_mrr@{k}"] for r in doc_rows])
            doc_agg[f"doc_ndcg@{k}"] = _mean([r[f"doc_ndcg@{k}"] for r in doc_rows])
        out["doc_retrieval"] = doc_agg

    gen_rows = [r["generation"] for r in per_task if r.get("generation") is not None]
    if gen_rows:
        gen_agg: Dict[str, Any] = {
            "num_answered": len(gen_rows),
            "token_f1": _mean([r["f1"] for r in gen_rows]),
            "rouge_l": _mean([r["rouge_l"] for r in gen_rows]),
            "exact_match": _mean([r["exact_match"] for r in gen_rows]),
        }
        judged = [r["judge"] for r in per_task if r.get("judge") is not None]
        if judged:
            gen_agg["num_judged"] = len(judged)
            gen_agg["judge_correctness"] = _mean([j["correctness"] for j in judged])
            gen_agg["judge_faithfulness"] = _mean([j["faithfulness"] for j in judged])
        out["generation"] = gen_agg

    eff_rows = [r["efficiency"] for r in per_task if r.get("efficiency") is not None]
    if eff_rows:
        out["efficiency"] = {
            "query_latency_ms": summarize_numbers(r["query_latency_ms"] for r in eff_rows),
            "retrieval_latency_ms": summarize_numbers(r["retrieval_latency_ms"] for r in eff_rows),
            "generation_latency_ms": summarize_numbers(r["generation_latency_ms"] for r in eff_rows),
            "total_latency_ms": summarize_numbers(r["total_latency_ms"] for r in eff_rows),
            "prompt_tokens": summarize_numbers(r["prompt_tokens"] for r in eff_rows),
            "completion_tokens": summarize_numbers(r["completion_tokens"] for r in eff_rows),
            "total_tokens": summarize_numbers(r["total_tokens"] for r in eff_rows),
        }

    return out


def _print_summary(report: Dict[str, Any]) -> None:
    ov = report["overall"]
    print(f"\n================ Evaluation Summary: {report['run_name']} ================")
    print(f"Tasks evaluated: {ov['num_tasks']}")
    if "retrieval" in ov:
        r = ov["retrieval"]
        print(
            f"[Retrieval ({int(r['num_qrel_tasks'])} qrel tasks)] "
            f"R@1={r.get('recall@1', 0):.4f} | R@3={r.get('recall@3', 0):.4f} | "
            f"R@5={r.get('recall@5', 0):.4f} | MRR@5={r.get('mrr@5', 0):.4f} | "
            f"nDCG@5={r.get('ndcg@5', 0):.4f}"
        )
    if "doc_retrieval" in ov:
        dr = ov["doc_retrieval"]
        print(
            f"[Doc-Level Retrieval] "
            f"DocR@5={dr.get('doc_recall@5', 0):.4f} | DocMRR@5={dr.get('doc_mrr@5', 0):.4f} | "
            f"DocnDCG@5={dr.get('doc_ndcg@5', 0):.4f}"
        )
    if "generation" in ov:
        g = ov["generation"]
        judge_part = ""
        if "judge_correctness" in g:
            judge_part = (
                f" | Judge-Correct={g['judge_correctness']:.3f}/5"
                f" | Judge-Faithful={g['judge_faithfulness']:.3f}/5"
                f" (n={g['num_judged']})"
            )
        print(
            f"[Generation ({g['num_answered']} answers)] "
            f"F1={g['token_f1']:.4f} | ROUGE-L={g['rouge_l']:.4f}{judge_part}"
        )
    if "efficiency" in ov:
        e = ov["efficiency"]
        print(
            f"[Efficiency] "
            f"Query={e['query_latency_ms']['mean']:.1f}ms | "
            f"Ret={e['retrieval_latency_ms']['mean']:.1f}ms | "
            f"Gen={e['generation_latency_ms']['mean']:.1f}ms | "
            f"Total={e['total_latency_ms']['mean']:.1f}ms | "
            f"PromptTok={e['prompt_tokens']['mean']:.1f}"
        )
    print("========================================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified MTRAG Evaluation Script.")
    parser.add_argument("--run-name", required=True, help="Experiment identifier shown in tables.")
    parser.add_argument("--conversations", required=True, help="Standardized conversations.jsonl.")
    parser.add_argument("--qrels", required=True, help="Passage-level qrels.json.")
    parser.add_argument("--qrels-doc", default=None, help="Optional document-level qrels_doc.json.")
    parser.add_argument("--retrieved", default=None, help="Retrieved passages JSONL file.")
    parser.add_argument("--answers", default=None, help="Generated answers JSONL file.")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5], help="Cutoffs K for retrieval metrics.")
    parser.add_argument("--use-judge", action="store_true", help="Enable LLM-as-a-Judge scoring.")
    parser.add_argument("--judge-provider", default="deepseek", help="Judge LLM provider.")
    parser.add_argument("--judge-model", default=None, help="Judge LLM model name.")
    parser.add_argument("--judge-base-url", default=None, help="Custom Judge LLM base URL.")
    parser.add_argument(
        "--judge-cache",
        default="results/cache/llm_judge_cache.json",
        help="Disk cache path for LLM judge outputs.",
    )
    parser.add_argument(
        "--judge-max-samples",
        type=int,
        default=0,
        help="Optional cap on judged samples (0 = judge all answered tasks).",
    )
    parser.add_argument("--output", required=True, help="Output eval_<run>.json report path.")
    parser.add_argument(
        "--details-output",
        default=None,
        help="Optional per-task detailed evaluation JSONL output path.",
    )
    args = parser.parse_args()

    if not args.retrieved and not args.answers:
        parser.error("Provide at least one of --retrieved or --answers.")

    tasks = read_jsonl(args.conversations)
    qrels: Dict[str, Dict[str, int]] = read_json(args.qrels)
    qrels_doc: Dict[str, Dict[str, int]] = read_json(args.qrels_doc) if args.qrels_doc else {}

    ret_map: Dict[str, Dict[str, Any]] = (
        {r["task_id"]: r for r in read_jsonl(args.retrieved)} if args.retrieved else {}
    )
    ans_map: Dict[str, Dict[str, Any]] = (
        {a["task_id"]: a for a in read_jsonl(args.answers)} if args.answers else {}
    )

    active_ids = set(ret_map.keys()) | set(ans_map.keys())
    active_tasks = [t for t in tasks if t["task_id"] in active_ids]
    if not active_tasks:
        raise ValueError("No matching task_ids found between conversations and prediction files.")

    judge: Optional[LLMJudge] = None
    if args.use_judge and ans_map:
        judge = LLMJudge(
            provider=args.judge_provider,
            model=args.judge_model,
            base_url=args.judge_base_url,
            cache_path=Path(args.judge_cache) if args.judge_cache else None,
        )

    per_task_records: List[Dict[str, Any]] = []
    judged_count = 0

    for task in tqdm(active_tasks, desc=f"Evaluate[{args.run_name}]"):
        tid = task["task_id"]
        rrec = ret_map.get(tid)
        arec = ans_map.get(tid)

        ret_metrics: Optional[Dict[str, float]] = None
        doc_metrics: Optional[Dict[str, float]] = None

        if rrec is not None:
            passages = rrec.get("retrieved_passages", [])
            pred_pids = deduplicate_ordered([str(p.get("passage_id", "")) for p in passages])
            if tid in qrels:
                rel = qrels[tid]
                ret_metrics = {}
                for k in args.ks:
                    ret_metrics[f"recall@{k}"] = recall_at_k(pred_pids, rel, k)
                    ret_metrics[f"hit@{k}"] = hit_at_k(pred_pids, rel, k)
                    ret_metrics[f"mrr@{k}"] = mrr_at_k(pred_pids, rel, k)
                    ret_metrics[f"ndcg@{k}"] = ndcg_at_k(pred_pids, rel, k)

            if qrels_doc and tid in qrels_doc:
                pred_dids = deduplicate_ordered(
                    [
                        str(p.get("doc_id") or passage_id_to_doc_id(str(p.get("passage_id", ""))))
                        for p in passages
                    ]
                )
                drel = qrels_doc[tid]
                doc_metrics = {}
                for k in args.ks:
                    doc_metrics[f"doc_recall@{k}"] = recall_at_k(pred_dids, drel, k)
                    doc_metrics[f"doc_mrr@{k}"] = mrr_at_k(pred_dids, drel, k)
                    doc_metrics[f"doc_ndcg@{k}"] = ndcg_at_k(pred_dids, drel, k)

        gen_metrics: Optional[Dict[str, float]] = None
        judge_res: Optional[Dict[str, Any]] = None
        if arec is not None:
            gen_metrics = best_lexical_scores(
                arec.get("answer", ""), task.get("gold_answers", [])
            )
            if judge is not None and (
                args.judge_max_samples <= 0 or judged_count < args.judge_max_samples
            ):
                passages = rrec.get("retrieved_passages", []) if rrec else []
                judge_res = judge.score(task, arec.get("answer", ""), passages)
                judged_count += 1

        q_lat = float(
            (arec.get("query_latency_ms") if arec else None)
            or (rrec.get("query_latency_ms") if rrec else 0.0)
            or 0.0
        )
        r_lat = float(
            (rrec.get("latency_ms") if rrec else None)
            or (arec.get("retrieval_latency_ms") if arec else 0.0)
            or 0.0
        )
        g_lat = float(arec.get("latency_ms", 0.0) if arec else 0.0)
        eff = {
            "query_latency_ms": q_lat,
            "retrieval_latency_ms": r_lat,
            "generation_latency_ms": g_lat,
            "total_latency_ms": q_lat + r_lat + g_lat,
            "prompt_tokens": float(arec.get("prompt_tokens", 0) if arec else 0),
            "completion_tokens": float(arec.get("completion_tokens", 0) if arec else 0),
            "total_tokens": float(arec.get("total_tokens", 0) if arec else 0),
        }

        per_task_records.append(
            {
                "task_id": tid,
                "domain": task.get("domain", "unknown"),
                "turn_id": int(task.get("turn_id", 1)),
                "answerability": task.get("metadata", {}).get("answerability", "UNKNOWN"),
                "retrieval": ret_metrics,
                "doc_retrieval": doc_metrics,
                "generation": gen_metrics,
                "judge": judge_res,
                "efficiency": eff,
            }
        )

    if judge is not None:
        judge.save_cache()

    # Aggregate overall and key breakdowns
    by_domain: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    by_turn: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    by_ans: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in per_task_records:
        by_domain[rec["domain"]].append(rec)
        bucket = "turn_1" if rec["turn_id"] == 1 else "multi_turn_2plus"
        by_turn[bucket].append(rec)
        by_ans[rec["answerability"]].append(rec)

    report = {
        "run_name": args.run_name,
        "inputs": {
            "conversations": args.conversations,
            "retrieved": args.retrieved,
            "answers": args.answers,
            "use_judge": bool(judge is not None),
        },
        "overall": _aggregate_subset(per_task_records, args.ks),
        "by_domain": {k: _aggregate_subset(v, args.ks) for k, v in sorted(by_domain.items())},
        "by_turn_depth": {k: _aggregate_subset(v, args.ks) for k, v in sorted(by_turn.items())},
        "by_answerability": {k: _aggregate_subset(v, args.ks) for k, v in sorted(by_ans.items())},
    }

    write_json(args.output, report)
    if args.details_output:
        write_jsonl(args.details_output, per_task_records)

    _print_summary(report)
    print(f"[evaluator] Saved report to {args.output}")


if __name__ == "__main__":
    main()
