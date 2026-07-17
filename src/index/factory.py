"""Factory + shared runtime context for index components.

Selects the vector backend from config (Chroma for local dev, Qdrant for the
deployed demo) and constructs the pinned embedder, keyword store, and symbol
graph. `IndexContext` is the single object retrieval and the API share.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.config import Settings, get_settings
from src.common.logging import get_logger
from src.index.bm25_store import BM25KeywordStore
from src.index.embedder import SentenceTransformerEmbedder
from src.index.graph import NetworkxSymbolGraph
from src.index.manifest import Manifest

log = get_logger("index.factory")


def make_embedder(settings: Settings | None = None) -> SentenceTransformerEmbedder:
    settings = settings or get_settings()
    return SentenceTransformerEmbedder(settings.embedding_model_id)


def make_vector_store(settings: Settings | None = None, dim: int = 384):
    settings = settings or get_settings()
    if settings.vector_backend == "qdrant":
        from src.index.qdrant_store import QdrantVectorStore

        return QdrantVectorStore(dim=dim)
    from src.index.chroma_store import ChromaVectorStore

    return ChromaVectorStore()


@dataclass
class IndexContext:
    embedder: SentenceTransformerEmbedder
    vector_store: object
    keyword_store: BM25KeywordStore
    graph: NetworkxSymbolGraph
    manifest: Manifest

    @property
    def ready(self) -> bool:
        return self.manifest.chunk_count > 0


def make_reranker():
    from src.retrieve.reranker import CrossEncoderReranker

    return CrossEncoderReranker()


def make_retriever(ctx: IndexContext, config=None):
    """Build a HybridRetriever bound to a loaded index context."""
    from src.retrieve.hybrid import HybridRetriever

    return HybridRetriever(
        embedder=ctx.embedder,
        vector_store=ctx.vector_store,
        keyword_store=ctx.keyword_store,
        graph=ctx.graph,
        reranker=make_reranker(),
        config=config,
    )


def load_context(settings: Settings | None = None) -> IndexContext:
    """Build a context bound to the persisted index (may be empty until an
    ingest has run)."""
    settings = settings or get_settings()
    embedder = make_embedder(settings)
    manifest = Manifest.load()
    dim = manifest.embedding_dim or 384
    return IndexContext(
        embedder=embedder,
        vector_store=make_vector_store(settings, dim=dim),
        keyword_store=BM25KeywordStore(),
        graph=NetworkxSymbolGraph(),
        manifest=manifest,
    )
