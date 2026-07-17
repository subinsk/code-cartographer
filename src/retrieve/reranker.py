"""Cross-encoder reranker.

Cross-encoder rerank is the single biggest retrieval-quality lever, so the
budgeter always selects from RERANKED candidates, never raw fusion output. The
model (`BAAI/bge-reranker-base`) scores each (query, passage) jointly. Imported
lazily; a `FakeReranker` keeps tests offline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Hit

log = get_logger("retrieve.reranker")


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model_id: str | None = None) -> None:
        self._model_id = model_id or get_settings().reranker_model_id
        self._model = None

    def _ensure(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("reranker.load", model=self._model_id)
            self._model = CrossEncoder(self._model_id)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        self._ensure()
        assert self._model is not None
        pairs = [[query, h.chunk.text] for h in hits]
        scores = self._model.predict(pairs)
        reranked = [
            Hit(chunk=h.chunk, score=float(s), source="rerank")
            for h, s in zip(hits, scores, strict=True)
        ]
        reranked.sort(key=lambda h: h.score, reverse=True)
        return reranked[:top_n]


class FakeReranker:
    """Deterministic reranker for tests: scores by query-token overlap."""

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        q = set(query.lower().split())
        scored = []
        for h in hits:
            overlap = len(q & set(h.chunk.text.lower().split()))
            scored.append(Hit(chunk=h.chunk, score=float(overlap), source="rerank"))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_n]
