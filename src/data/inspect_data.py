"""Inspect standardized MTRAG conversations and their gold passages/answers.

Usage:
    python -m src.data.inspect_data --data-dir data/processed/smoke_govt --conv-index 0
    python -m src.data.inspect_data --data-dir data/processed/govt --max-turns 4
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
from typing import Any, Dict, List

from src.io_utils import iter_jsonl, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretty-print a standardized MTRAG conversation.")
    parser.add_argument(
        "--data-dir",
        default="data/processed/smoke_govt",
        help="Directory containing conversations.jsonl and corpus_passages.jsonl.",
    )
    parser.add_argument("--conv-index", type=int, default=0, help="Conversation index to display.")
    parser.add_argument("--max-turns", type=int, default=4, help="Max turns to print.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    tasks = read_jsonl(data_dir / "conversations.jsonl")
    by_conv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in tasks:
        by_conv[t["conv_id"]].append(t)

    conv_ids = sorted(by_conv.keys())
    if not conv_ids:
        print("No conversations found.")
        return
    cid = conv_ids[min(args.conv_index, len(conv_ids) - 1)]
    turns = sorted(by_conv[cid], key=lambda x: x["turn_id"])[: args.max_turns]

    needed_pids = {pid for t in turns for pid in t.get("gold_passage_ids", [])}
    passage_lookup: Dict[str, Dict[str, Any]] = {}
    corpus_path = data_dir / "corpus_passages.jsonl"
    if corpus_path.exists() and needed_pids:
        for rec in iter_jsonl(corpus_path):
            if rec["passage_id"] in needed_pids:
                passage_lookup[rec["passage_id"]] = rec
                if len(passage_lookup) == len(needed_pids):
                    break

    print(f"=== Conversation {cid} (domain={turns[0]['domain']}, total_turns={len(by_conv[cid])}) ===")
    for t in turns:
        meta = t.get("metadata", {})
        print(f"\n--- Turn {t['turn_id']} | task_id={t['task_id']} | {meta.get('answerability')} | {meta.get('multi_turn_types')} ---")
        print(f"  History turns   : {len(t.get('history', []))}")
        print(f"  Current Query   : {t['current_query']}")
        if meta.get("official_rewrite"):
            print(f"  Official Rewrite: {meta['official_rewrite']}")
        gold_ans = t.get("gold_answers", [""])[0] if t.get("gold_answers") else ""
        print(f"  Gold Answer     : {gold_ans[:240]}{'...' if len(gold_ans) > 240 else ''}")
        print(f"  Gold Passages   : {t.get('gold_passage_ids', [])}")
        for pid in t.get("gold_passage_ids", [])[:2]:
            p = passage_lookup.get(pid)
            if p:
                snippet = p["text"].replace("\n", " ")[:180]
                print(f"    [{pid}] ({p.get('title', '')[:60]}): {snippet}...")


if __name__ == "__main__":
    main()
