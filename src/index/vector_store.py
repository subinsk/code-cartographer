"""VectorStore interface.

Concrete backends (Chroma for dev, Qdrant for the demo) implement this so
retrieve/ never imports a specific DB.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.types import Chunk, Hit

Filter = dict


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(
        self, vector: list[float], k: int, flt: Filter | None = None
    ) -> list[Hit]: ...

    def delete_by_file(self, path: str) -> None: ...

    def count(self) -> int: ...
