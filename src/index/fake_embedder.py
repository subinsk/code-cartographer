"""Deterministic hash-based fake `Embedder` for tests (no torch).

Produces stable unit vectors so vector-store and indexer tests run fast and
offline. Not semantically meaningful, only used where retrieval *quality*
isn't under test."""

from __future__ import annotations

import hashlib
import math


class FakeEmbedder:
    def __init__(self, dim: int = 32, model_id: str = "fake-embedder-v1") -> None:
        self._dim = dim
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        for tok in text.split():
            h = int(hashlib.sha1(tok.encode()).hexdigest(), 16)
            v[h % self._dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)
