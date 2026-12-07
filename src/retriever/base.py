"""Abstract base interface for Retrievers (Direction 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List


class BaseRetriever(ABC):
    name: str = "base"

    @abstractmethod
    def build_index(self, corpus_path: Path) -> None:
        """Build an index from a standardized passage JSONL corpus."""
        raise NotImplementedError

    @abstractmethod
    def save_index(self, index_dir: Path) -> None:
        """Persist the built index to disk."""
        raise NotImplementedError

    @abstractmethod
    def load_index(self, index_dir: Path) -> None:
        """Load a previously saved index from disk."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k retrieved passage dicts matching `RetrievedPassage` schema."""
        raise NotImplementedError
