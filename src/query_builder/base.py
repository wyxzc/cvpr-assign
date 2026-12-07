"""Abstract base interface for Query Builders (Direction 1).

Member B can subclass `BaseQueryBuilder` and register new methods in `methods.py`
or write a standalone script that produces `queries_<method>.jsonl` matching `src/schemas.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from src.schemas import QueryRecord


class BaseQueryBuilder(ABC):
    name: str = "base"

    @abstractmethod
    def build(self, task: Dict[str, Any]) -> QueryRecord:
        """Transform a standardized conversation task into a retrieval query."""
        raise NotImplementedError
