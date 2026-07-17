"""KeywordStore (BM25) interface.

Sparse retrieval over chunk text + symbol names catches exact identifier
matches dense retrieval misses.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.types import Chunk, Hit


@runtime_checkable
class KeywordStore(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[Hit]: ...

    def delete_by_file(self, path: str) -> None: ...
