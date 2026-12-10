"""Concurrent, resume-safe wrappers for downstream RAG generation & LLM-as-a-Judge.

Strictly reuses the exact prompts, schemas, cache keys, and models of:
  - `src.generator.prompts.build_rag_messages`
  - `src.schemas.AnswerRecord`
  - `src.evaluator.llm_judge.LLMJudge`

Zero modifications to `src/`. After warming `results/cache/llm_judge_cache.json`,
run the untouched `src.evaluator.run_eval --use-judge` to produce official reports.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from tqdm import tqdm

from src.evaluator.llm_judge import JUDGE_SYSTEM_PROMPT, LLMJudge, _parse_judge_json
from src.generator.prompts import build_rag_messages
from src.io_utils import append_jsonl, ensure_parent, read_json, read_jsonl, write_json, write_jsonl
from src.llm_client import OpenAICompatClient
from src.schemas import AnswerRecord


def run_generate_concurrent(
    conversations_path: Path,
    retrieved_path: Path,
    output_path: Path,
    provider: str = "vllm",
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "qwen3-8b",
    disable_thinking: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_passages: int = 5,
    max_history_messages: int = 6,
    max_passage_chars: int = 2000,
    workers: int = 16,
    resume: bool = True,
) -> None:
    tasks = read_jsonl(conversations_path)
    ret_map = {r["task_id"]: r for r in read_jsonl(retrieved_path)}
    active_tasks = [t for t in tasks if t["task_id"] in ret_map]

    out_path = ensure_parent(output_path)
    done_map: Dict[str, Dict[str, Any]] = {}
    if resume and out_path.exists():
        for rec in read_jsonl(out_path):
            tid = rec.get("task_id")
            if tid in ret_map:
                done_map[tid] = rec
        if done_map:
            print(f"[fast_gen] Resuming {out_path.name}: {len(done_map)}/{len(active_tasks)} done.")
    elif out_path.exists():
        out_path.unlink()

    pending = [t for t in active_tasks if t["task_id"] not in done_map]
    if pending:
        client = OpenAICompatClient(provider=provider, model=model, base_url=base_url)
        io_lock = threading.Lock()

        def _gen_one(task: Dict[str, Any]) -> None:
            tid = task["task_id"]
            rrec = ret_map[tid]
            messages, used_pids = build_rag_messages(
                task=task,
                passages=rrec.get("retrieved_passages", []),
                max_passages=max_passages,
                max_history_messages=max_history_messages,
                max_passage_chars=max_passage_chars,
            )
            resp = client.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                disable_thinking=disable_thinking,
            )
            rec = AnswerRecord(
                task_id=tid,
                domain=task["domain"],
                query=rrec.get("query", task["current_query"]),
                answer=resp.content,
                model=resp.model,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                latency_ms=resp.latency_ms,
                query_latency_ms=float(rrec.get("query_latency_ms", 0.0) or 0.0),
                retrieval_latency_ms=float(rrec.get("latency_ms", 0.0) or 0.0),
                context_passage_ids=used_pids,
                extra={
                    "provider": provider,
                    "retriever_name": rrec.get("retriever_name", ""),
                    "max_passages": max_passages,
                    "max_history_messages": max_history_messages,
                },
            ).to_dict()
            with io_lock:
                done_map[tid] = rec
                append_jsonl(out_path, rec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_gen_one, t) for t in pending]
            for fut in tqdm(
                concurrent.futures.as_completed(futs),
                total=len(futs),
                desc=f"Gen[{out_path.stem}]",
            ):
                fut.result()

    # Write final strictly ordered JSONL matching conversations order
    ordered = [done_map[t["task_id"]] for t in active_tasks]
    write_jsonl(out_path, ordered)
    mean_lat = sum(r.get("latency_ms", 0.0) for r in ordered) / max(1, len(ordered))
    mean_pt = sum(r.get("prompt_tokens", 0) for r in ordered) / max(1, len(ordered))
    print(
        f"[fast_gen] Saved {len(ordered)} answers -> {out_path} "
        f"(mean gen_lat={mean_lat:.1f}ms, mean prompt_tok={mean_pt:.1f})"
    )


def _judge_cache_key(model: str, task_id: str, answer: str, passage_ids: List[str]) -> str:
    payload = f"{model}||{task_id}||{answer}||{'|'.join(passage_ids)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def warm_judge_cache_concurrent(
    conversations_path: Path,
    retrieved_path: Path,
    answers_path: Path,
    cache_path: Path,
    provider: str = "deepseek",
    model: str = "deepseek-flash",
    base_url: str | None = None,
    workers: int = 16,
    save_every: int = 50,
) -> None:
    tasks = read_jsonl(conversations_path)
    ret_map = {r["task_id"]: r for r in read_jsonl(retrieved_path)}
    ans_map = {a["task_id"]: a for a in read_jsonl(answers_path)}

    client = OpenAICompatClient(provider=provider, model=model, base_url=base_url, max_retries=5)
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache = read_json(cache_path)
        except Exception:
            cache = {}

    # Build unique uncached judge jobs
    pending_jobs: List[tuple[str, Dict[str, Any], str, List[Dict[str, Any]]]] = []
    seen_keys: Set[str] = set()
    for task in tasks:
        tid = task["task_id"]
        if tid not in ans_map:
            continue
        ans = ans_map[tid].get("answer", "")
        passages = ret_map.get(tid, {}).get("retrieved_passages", [])
        pids = [str(p.get("passage_id", "")) for p in passages]
        ckey = _judge_cache_key(client.model, tid, ans, pids)
        if ckey in cache or ckey in seen_keys:
            continue
        seen_keys.add(ckey)
        pending_jobs.append((ckey, task, ans, passages))

    total_answered = sum(1 for t in tasks if t["task_id"] in ans_map)
    cached_hits = total_answered - len(pending_jobs)
    print(
        f"[fast_judge] {answers_path.name}: {cached_hits}/{total_answered} cache hits, "
        f"{len(pending_jobs)} API calls needed ({client.model}, workers={workers})."
    )
    if not pending_jobs:
        return

    cache_lock = threading.Lock()
    completed_since_save = 0

    def _score_one(job: tuple[str, Dict[str, Any], str, List[Dict[str, Any]]]) -> None:
        nonlocal completed_since_save
        ckey, task, candidate_answer, retrieved_passages = job

        history = task.get("history", [])[-4:]
        hist_text = "\n".join(
            f"{'User' if h.get('role') == 'user' else 'Assistant'}: {h.get('text', '').strip()}"
            for h in history
        ) or "(None)"
        ref_answer = (task.get("gold_answers") or ["(No reference answer)"])[0]
        answerability = task.get("metadata", {}).get("answerability", "UNKNOWN")

        passage_blocks = []
        for idx, p in enumerate(retrieved_passages[:5], start=1):
            txt = (p.get("text") or "").strip()[:1200]
            passage_blocks.append(f"[Passage {idx}] {txt}")
        passages_text = "\n\n".join(passage_blocks) if passage_blocks else "(None)"

        user_prompt = (
            f"Answerability Label: {answerability}\n\n"
            f"Conversation History:\n{hist_text}\n\n"
            f"Latest User Question:\n{task.get('current_query', '')}\n\n"
            f"Reference Answer:\n{ref_answer}\n\n"
            f"Retrieved Passages:\n{passages_text}\n\n"
            f"Candidate Answer:\n{candidate_answer}\n\n"
            "Return ONLY the JSON judgment."
        )

        resp = client.chat(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=200,
            disable_thinking=(provider == "deepseek" and client.model == "deepseek-flash"),
        )
        result = _parse_judge_json(resp.content)
        result["judge_model"] = resp.model
        result["judge_tokens"] = resp.total_tokens

        with cache_lock:
            cache[ckey] = result
            completed_since_save += 1
            if completed_since_save >= save_every:
                write_json(cache_path, cache)
                completed_since_save = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_score_one, job) for job in pending_jobs]
        for fut in tqdm(
            concurrent.futures.as_completed(futs),
            total=len(futs),
            desc=f"Judge[{answers_path.stem}]",
        ):
            fut.result()

    write_json(cache_path, cache)
    print(f"[fast_judge] Cache saved ({len(cache)} total entries) -> {cache_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast concurrent E2E generation and LLM judge helper.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--conversations", required=True)
    p_gen.add_argument("--retrieved", required=True)
    p_gen.add_argument("--output", required=True)
    p_gen.add_argument("--provider", default="vllm")
    p_gen.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_gen.add_argument("--model", default="qwen3-8b")
    p_gen.add_argument("--disable-thinking", action="store_true")
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--max-tokens", type=int, default=512)
    p_gen.add_argument("--max-passages", type=int, default=5)
    p_gen.add_argument("--max-history-messages", type=int, default=6)
    p_gen.add_argument("--workers", type=int, default=16)
    p_gen.add_argument("--resume", action="store_true")

    p_j = sub.add_parser("judge")
    p_j.add_argument("--conversations", required=True)
    p_j.add_argument("--retrieved", required=True)
    p_j.add_argument("--answers", required=True)
    p_j.add_argument("--cache", default="results/cache/llm_judge_cache.json")
    p_j.add_argument("--provider", default="deepseek")
    p_j.add_argument("--model", default="deepseek-flash")
    p_j.add_argument("--base-url", default=None)
    p_j.add_argument("--workers", type=int, default=16)

    args = parser.parse_args()
    if args.cmd == "generate":
        run_generate_concurrent(
            conversations_path=Path(args.conversations),
            retrieved_path=Path(args.retrieved),
            output_path=Path(args.output),
            provider=args.provider,
            base_url=args.base_url,
            model=args.model,
            disable_thinking=args.disable_thinking,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_passages=args.max_passages,
            max_history_messages=args.max_history_messages,
            workers=args.workers,
            resume=args.resume,
        )
    elif args.cmd == "judge":
        warm_judge_cache_concurrent(
            conversations_path=Path(args.conversations),
            retrieved_path=Path(args.retrieved),
            answers_path=Path(args.answers),
            cache_path=Path(args.cache),
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
