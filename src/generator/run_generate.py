"""Unified RAG Generation CLI (`conversations.jsonl` + `retrieved_*.jsonl` -> `answers_*.jsonl`).

Usage:
    # Local smoke test using DeepSeek API (key from private.py or DEEPSEEK_API_KEY)
    python -m src.generator.run_generate \
        --conversations data/processed/smoke_govt/conversations.jsonl \
        --retrieved results/smoke/retrieved_bm25_current.jsonl \
        --provider deepseek --model deepseek-chat \
        --output results/smoke/answers_smoke_deepseek.jsonl

    # Full experiment using local vLLM Open-Weight model (e.g., Qwen2.5-7B-Instruct)
    python -m src.generator.run_generate \
        --conversations data/processed/all/conversations.jsonl \
        --retrieved results/full/retrieved_bge_large_current.jsonl \
        --provider vllm --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
        --output results/full/answers_baseline_qwen7b.jsonl --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict

from filelock import FileLock, Timeout
from tqdm import tqdm

from src.generator.prompts import build_rag_messages
from src.io_utils import append_jsonl, ensure_parent, read_json, read_jsonl, write_jsonl
from src.llm_client import OpenAICompatClient
from src.schemas import AnswerRecord


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prepare_output(path, manifest, resume):
    metadata = path.with_suffix(path.suffix + ".run.json")
    if resume and path.exists() and path.stat().st_size:
        if not metadata.exists() or read_json(metadata) != manifest:
            raise ValueError(f"Cannot verify a matching run for {path}. Choose a new output path.")
        records = read_jsonl(path)
        unique = {}
        for record in records:
            tid = record["task_id"]
            if tid not in manifest["tasks"]:
                raise ValueError(f"Unexpected task {tid} in {path}. Choose a new output path.")
            unique.setdefault(tid, record)
        if len(unique) != len(records):
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temp_path = Path(tmp.name)
            write_jsonl(temp_path, unique.values())
            temp_path.replace(path)
        return set(unique)

    # Clear old answers before publishing metadata for a new run.
    path.write_bytes(b"")
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(manifest, tmp, indent=2, sort_keys=True)
    Path(tmp.name).replace(metadata)
    return set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded RAG answers for MTRAG tasks.")
    parser.add_argument("--conversations", required=True, help="Input conversations.jsonl path.")
    parser.add_argument("--retrieved", required=True, help="Input retrieved_*.jsonl path.")
    parser.add_argument("--output", required=True, help="Output answers_*.jsonl path.")
    parser.add_argument(
        "--provider",
        default="deepseek",
        choices=["deepseek", "vllm", "openai", "dashscope"],
        help="LLM backend provider.",
    )
    parser.add_argument("--model", default=None, help="Model name (defaults to provider preset).")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max generation tokens.")
    parser.add_argument("--disable-thinking", action="store_true", help="Disable thinking in a compatible vLLM chat template.")
    parser.add_argument("--max-passages", type=int, default=5, help="Top passages passed to LLM.")
    parser.add_argument(
        "--max-history-messages",
        type=int,
        default=6,
        help="Max prior dialogue messages included in prompt (0 = no history).",
    )
    parser.add_argument(
        "--max-passage-chars",
        type=int,
        default=2000,
        help="Per-passage character cap (0 = unlimited).",
    )
    parser.add_argument(
        "--max-total-context-chars",
        type=int,
        default=0,
        help="Total retrieved context character budget (0 = unlimited; useful for Direction 2).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional task limit for quick debugging.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file without re-running completed tasks.",
    )
    args = parser.parse_args()
    if args.disable_thinking and args.provider != "vllm":
        parser.error("--disable-thinking requires --provider vllm")

    tasks = read_jsonl(args.conversations)
    retrieved_list = read_jsonl(args.retrieved)
    retrieved_map: Dict[str, Dict[str, Any]] = {r["task_id"]: r for r in retrieved_list}

    # Filter tasks to those present in retrieved file (supports subset runs cleanly)
    active_tasks = [t for t in tasks if t["task_id"] in retrieved_map]
    if args.limit > 0:
        active_tasks = active_tasks[: args.limit]
    if not active_tasks:
        raise ValueError("No overlapping task_ids between --conversations and --retrieved.")

    out_path = ensure_parent(args.output)
    try:
        with FileLock(str(out_path) + ".lock", timeout=0):
            _generate(args, active_tasks, retrieved_map, out_path)
    except Timeout:
        parser.error(f"Another generator is writing {out_path}.")


def _generate(args, active_tasks, retrieved_map, out_path):
    client = OpenAICompatClient(
        provider=args.provider, model=args.model, base_url=args.base_url
    )
    prompt_options = {
        "max_passages": args.max_passages,
        "max_history_messages": args.max_history_messages,
        "max_passage_chars": args.max_passage_chars,
        "max_total_context_chars": args.max_total_context_chars,
    }
    chat_options = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "disable_thinking": args.disable_thinking,
    }
    prompts = {}
    task_hashes = {}
    for task in active_tasks:
        tid = task["task_id"]
        rrec = retrieved_map[tid]
        messages, used_pids = build_rag_messages(
            task=task, passages=rrec.get("retrieved_passages", []), **prompt_options
        )
        prompts[tid] = (messages, used_pids)
        task_hashes[tid] = _digest({
            "messages": messages, "context_passage_ids": used_pids,
            "domain": task["domain"], "query": rrec.get("query", task["current_query"]),
            "retriever_name": rrec.get("retriever_name", ""),
        })

    manifest = {
        "version": 1, "provider": args.provider, "model": client.model,
        "endpoint_sha256": _digest(client.base_url),
        **prompt_options, **chat_options, "tasks": task_hashes,
    }
    done_ids = _prepare_output(out_path, manifest, args.resume)
    if done_ids:
        print(f"[generator] Resuming: skipping {len(done_ids)} already completed tasks.")
    for task in tqdm(active_tasks, desc=f"Generate[{client.model}]"):
        tid = task["task_id"]
        if tid in done_ids:
            continue
        rrec = retrieved_map[tid]
        messages, used_pids = prompts[tid]
        resp = client.chat(messages=messages, **chat_options)
        ans_rec = AnswerRecord(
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
                "provider": args.provider,
                "retriever_name": rrec.get("retriever_name", ""),
                "max_passages": args.max_passages,
                "max_history_messages": args.max_history_messages,
            },
        ).to_dict()

        append_jsonl(out_path, ans_rec)

    all_out = read_jsonl(out_path)
    mean_lat = sum(r.get("latency_ms", 0.0) for r in all_out) / max(1, len(all_out))
    mean_ptok = sum(r.get("prompt_tokens", 0) for r in all_out) / max(1, len(all_out))
    print(
        f"[generator] Saved {len(all_out)} answers to {out_path} "
        f"(mean latency: {mean_lat:.1f} ms, mean prompt_tokens: {mean_ptok:.1f})."
    )


if __name__ == "__main__":
    main()
