"""Retriever interface.

The hybrid retriever (dense + BM25 + graph expansion + rerank + budgeting)
implements this. RetrievalResult carries chunks + provenance so the generator
can build verifiable citations.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.types import RetrievalResult, TokenBudget


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, budget: TokenBudget) -> RetrievalResult: ...
