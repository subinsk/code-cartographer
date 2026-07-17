"""Chroma-backed `VectorStore`.

Persistent on disk. Cosine space (embeddings are normalized). Metadata is
flattened per `_serde` so a search Hit rebuilds a full Chunk with citation
metadata intact. chromadb is imported lazily.
"""

from __future__ import annotations

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Chunk, Hit
from src.index._serde import chunk_to_metadata, metadata_to_chunk

log = get_logger("index.chroma")


class ChromaVectorStore:
    def __init__(self, path: str | None = None, collection: str | None = None) -> None:
        import chromadb

        settings = get_settings()
        self._client = chromadb.PersistentClient(path=path or settings.chroma_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection or settings.qdrant_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[chunk_to_metadata(c) for c in chunks],
        )

    def search(self, vector: list[float], k: int, flt: dict | None = None) -> list[Hit]:
        res = self._collection.query(
            query_embeddings=[vector],
            n_results=k,
            where=flt or None,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[Hit] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for _id, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            chunk = metadata_to_chunk(meta, doc)
            hits.append(Hit(chunk=chunk, score=1.0 - float(dist), source="dense"))
        return hits

    def delete_by_file(self, path: str) -> None:
        self._collection.delete(where={"file": path})

    def count(self) -> int:
        return self._collection.count()
