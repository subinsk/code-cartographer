"""Embedder interface.

The embedding model is PINNED: the `model_id` used to build the index must be
the exact one used at query time. Implementations store the id
so a mismatch is a hard error, never a silent degrade.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...
