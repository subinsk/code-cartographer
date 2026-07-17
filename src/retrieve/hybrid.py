"""Hybrid retriever: dense + BM25 -> RRF -> graph expansion -> rerank ->
budget. Implements the `Retriever` interface.

Ablation toggles (`RetrieveConfig`) let the eval harness measure each stage's
contribution without code
changes. Every stage records counts into the result trace for the agent trace,
the demo panel, and debugging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.common.logging import get_logger
from src.common.metrics import RETRIEVAL_LATENCY
from src.common.types import EdgeKind, Hit, RetrievalResult, Symbol, TokenBudget
from src.retrieve.budgeter import select_within_budget
from src.retrieve.reranker import Reranker
from src.retrieve.rrf import reciprocal_rank_fusion

log = get_logger("retrieve.hybrid")


@dataclass
class RetrieveConfig:
    dense_k: int = 30
    sparse_k: int = 30
    fusion_top: int = 40
    graph_seeds: int = 5
    rerank_top: int = 12
    use_dense: bool = True
    use_bm25: bool = True
    use_graph: bool = True
    use_rerank: bool = True


def _qualified(chunk) -> str | None:
    if not chunk.symbol_name:
        return None
    return f"{chunk.parent_symbol}.{chunk.symbol_name}" if chunk.parent_symbol else chunk.symbol_name


class HybridRetriever:
    def __init__(
        self,
        embedder,
        vector_store,
        keyword_store,
        graph=None,
        reranker: Reranker | None = None,
        config: RetrieveConfig | None = None,
    ):
        self.embedder = embedder
        self.vector = vector_store
        self.keyword = keyword_store
        self.graph = graph
        self.reranker = reranker
        self.config = config or RetrieveConfig()

    def retrieve(self, query: str, budget: TokenBudget) -> RetrievalResult:
        cfg = self.config
        start = time.perf_counter()
        trace: dict = {"query": query}

        lists: list[list[Hit]] = []
        if cfg.use_dense:
            dense = self.vector.search(self.embedder.embed_query(query), k=cfg.dense_k)
            trace["dense"] = len(dense)
            lists.append(dense)
        if cfg.use_bm25:
            sparse = self.keyword.search(query, k=cfg.sparse_k)
            trace["bm25"] = len(sparse)
            lists.append(sparse)

        fused = reciprocal_rank_fusion(lists, top_n=cfg.fusion_top) if lists else []
        trace["fused"] = len(fused)

        candidates = list(fused)
        if cfg.use_graph and self.graph is not None:
            expanded = self._expand_via_graph(fused[: cfg.graph_seeds])
            trace["graph_expanded"] = len(expanded)
            have = {h.chunk.id for h in candidates}
            for h in expanded:
                if h.chunk.id not in have:
                    candidates.append(h)
                    have.add(h.chunk.id)

        if cfg.use_rerank and self.reranker is not None and candidates:
            ranked = self.reranker.rerank(query, candidates, top_n=cfg.rerank_top)
        else:
            ranked = sorted(candidates, key=lambda h: h.score, reverse=True)[: cfg.rerank_top]
        trace["reranked"] = len(ranked)

        selected = select_within_budget(ranked, budget)
        trace["selected"] = len(selected)
        trace["latency_s"] = round(time.perf_counter() - start, 4)
        RETRIEVAL_LATENCY.labels(stage="hybrid").observe(trace["latency_s"])

        log.info("retrieve.done", **{k: v for k, v in trace.items() if k != "query"})
        return RetrievalResult(chunks=[h.chunk for h in selected], hits=selected, trace=trace)

    def _expand_via_graph(self, seeds: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        for seed in seeds:
            qualified = _qualified(seed.chunk)
            if not qualified:
                continue
            sym_id = Symbol.make_id(seed.chunk.file, qualified)
            neighbors = self.graph.neighbors(sym_id, {EdgeKind.CALLS, EdgeKind.DEFINES})
            for nb in neighbors:
                for chunk in self.keyword.chunks_for_symbol(nb.file, nb.name):
                    out.append(Hit(chunk=chunk, score=seed.score * 0.5, source="graph"))
        return out
