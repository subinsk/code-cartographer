"""Shared eval harness: build a real index for a gold set and construct
retrievers with arbitrary ablation configs.

Retrieval QUALITY is measured with the real pinned embedder + cross-encoder
reranker (no Groq needed). The index is built once per repo under a dedicated
eval data dir, then reused across ablations.
"""

from __future__ import annotations

from pathlib import Path

from eval.datasets.schema import GoldSet, resolve_source
from src.common.logging import get_logger
from src.index.bm25_store import BM25KeywordStore
from src.index.chroma_store import ChromaVectorStore
from src.index.embedder import SentenceTransformerEmbedder
from src.index.graph import NetworkxSymbolGraph
from src.index.indexer import Indexer
from src.ingest.pipeline import ingest_source
from src.retrieve.hybrid import HybridRetriever, RetrieveConfig
from src.retrieve.reranker import CrossEncoderReranker, FakeReranker

log = get_logger("eval.harness")


class EvalIndex:
    def __init__(self, gold: GoldSet, base_dir: str = ".data/eval", use_fake_models: bool = False):
        self.data_dir = Path(base_dir) / gold.repo
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if use_fake_models:
            from src.index.fake_embedder import FakeEmbedder

            self.embedder = FakeEmbedder()
        else:
            self.embedder = SentenceTransformerEmbedder()
        self.vector = ChromaVectorStore(
            path=str(self.data_dir / "chroma"), collection=f"eval_{gold.repo}"
        )
        self._use_fake = use_fake_models
        self._reranker = FakeReranker() if use_fake_models else CrossEncoderReranker()
        self._built = False

    def build(self, gold: GoldSet) -> None:
        source = resolve_source(gold)
        result = ingest_source(source, gold.mode)
        Indexer(self.embedder, self.vector, data_dir=str(self.data_dir)).index(result, force=True)
        self._built = True
        log.info("eval.index_built", repo=gold.repo, chunks=len(result.chunks))

    def retriever(self, config: RetrieveConfig) -> HybridRetriever:
        return HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector,
            keyword_store=BM25KeywordStore(path=str(self.data_dir)),
            graph=NetworkxSymbolGraph(path=str(self.data_dir)),
            reranker=self._reranker,
            config=config,
        )


ABLATIONS: list[tuple[str, RetrieveConfig]] = [
    ("dense_only", RetrieveConfig(use_bm25=False, use_graph=False, use_rerank=False)),
    ("+bm25", RetrieveConfig(use_graph=False, use_rerank=False)),
    ("+rerank", RetrieveConfig(use_graph=False, use_rerank=True)),
    ("+graph", RetrieveConfig(use_graph=True, use_rerank=True)),
]
