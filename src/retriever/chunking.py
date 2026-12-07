"""Document chunking utilities for Direction 2 (Member C's Chunk Size experiments).

Re-chunks `corpus_documents.jsonl` into custom passage sizes while preserving `doc_id`,
so Member C can evaluate Chunk Size trade-offs using `qrels_doc.json` + downstream answers.

Usage:
    python -m src.retriever.chunking \
        --documents data/processed/govt/corpus_documents.jsonl \
        --output data/processed/govt/corpus_chunks_256.jsonl \
        --chunk-size 256 --chunk-overlap 32
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterator, List

from src.io_utils import iter_jsonl, write_jsonl


def chunk_text_words(text: str, chunk_size: int = 512, chunk_overlap: int = 64) -> List[str]:
    """Word-based sliding window chunker (fast, tokenizer-agnostic)."""
    words = text.split()
    if not words:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    step = max(1, chunk_size - max(0, chunk_overlap))
    chunks: List[str] = []
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def iter_chunked_documents(
    doc_corpus_path: Path, chunk_size: int = 512, chunk_overlap: int = 64
) -> Iterator[Dict[str, str]]:
    for doc in iter_jsonl(doc_corpus_path):
        doc_id = str(doc["doc_id"])
        domain = str(doc.get("domain", ""))
        title = (doc.get("title") or "").strip()
        url = (doc.get("url") or "").strip()
        text = (doc.get("text") or "").strip()
        pieces = chunk_text_words(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            yield {
                "passage_id": f"{doc_id}__chunk{idx}",
                "doc_id": doc_id,
                "domain": domain,
                "title": title,
                "text": piece,
                "url": url,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-chunk document corpus for Chunk Size experiments.")
    parser.add_argument("--documents", required=True, help="Input corpus_documents.jsonl path.")
    parser.add_argument("--output", required=True, help="Output chunked passage JSONL path.")
    parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size in words.")
    parser.add_argument("--chunk-overlap", type=int, default=64, help="Overlap in words.")
    args = parser.parse_args()

    count = write_jsonl(
        args.output,
        iter_chunked_documents(
            Path(args.documents),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        ),
    )
    print(
        f"[chunking] Generated {count} chunks (size={args.chunk_size}, overlap={args.chunk_overlap}) "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()
