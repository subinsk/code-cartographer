"""Qdrant-backed `VectorStore` for the deployed demo.

Same interface as the Chroma store; selected via `CC_VECTOR_BACKEND=qdrant`.
qdrant-client is imported lazily. Uses a deterministic UUID derived from the
chunk id as the point id (Qdrant requires int/UUID ids).
"""

from __future__ import annotations

import uuid

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Chunk, Hit
from src.index._serde import chunk_to_metadata, metadata_to_chunk

log = get_logger("index.qdrant")

_NAMESPACE = uuid.UUID("8f14e45f-ceea-4e0a-9f2b-000000000001")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantVectorStore:
    def __init__(self, url: str | None = None, collection: str | None = None, dim: int = 384):
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        settings = get_settings()
        self._qm = qm
        self._client = QdrantClient(url=url or settings.qdrant_url)
        self._collection = collection or settings.qdrant_collection
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
            self._client.create_payload_index(
                self._collection, "file", qm.PayloadSchemaType.KEYWORD
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        points = [
            self._qm.PointStruct(
                id=_point_id(c.id),
                vector=vec,
                payload={**chunk_to_metadata(c), "text": c.text},
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(self._collection, points=points)

    def search(self, vector: list[float], k: int, flt: dict | None = None) -> list[Hit]:
        qfilter = None
        if flt:
            qfilter = self._qm.Filter(
                must=[
                    self._qm.FieldCondition(key=key, match=self._qm.MatchValue(value=val))
                    for key, val in flt.items()
                ]
            )
        res = self._client.search(
            self._collection, query_vector=vector, limit=k, query_filter=qfilter
        )
        hits: list[Hit] = []
        for point in res:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            hits.append(
                Hit(chunk=metadata_to_chunk(payload, text), score=float(point.score), source="dense")
            )
        return hits

    def delete_by_file(self, path: str) -> None:
        self._client.delete(
            self._collection,
            points_selector=self._qm.FilterSelector(
                filter=self._qm.Filter(
                    must=[self._qm.FieldCondition(key="file", match=self._qm.MatchValue(value=path))]
                )
            ),
        )

    def count(self) -> int:
        return int(self._client.count(self._collection).count)
