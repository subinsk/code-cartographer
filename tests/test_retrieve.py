from pathlib import Path

from src.common.types import Chunk, Hit, TokenBudget
from src.index.bm25_store import BM25KeywordStore
from src.index.chroma_store import ChromaVectorStore
from src.index.fake_embedder import FakeEmbedder
from src.index.graph import NetworkxSymbolGraph
from src.index.indexer import Indexer
from src.ingest.pipeline import ingest_path
from src.retrieve.budgeter import _order_for_lost_in_middle, select_within_budget
from src.retrieve.hybrid import HybridRetriever, RetrieveConfig
from src.retrieve.reranker import FakeReranker
from src.retrieve.rrf import reciprocal_rank_fusion

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _hit(cid: str, score: float, source: str, text: str = "x") -> Hit:
    c = Chunk("f.py", 1, 2, "python", text, "b", symbol_name=cid, id=cid)
    return Hit(chunk=c, score=score, source=source)


def test_rrf_rewards_agreement():
    dense = [_hit("a", 0.9, "dense"), _hit("b", 0.8, "dense")]
    sparse = [_hit("b", 5.0, "bm25"), _hit("c", 4.0, "bm25")]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert fused[0].chunk.id == "b"
    assert "bm25" in fused[0].source and "dense" in fused[0].source


def test_budget_drops_chunks_over_limit():
    big = "word " * 400
    hits = [_hit(str(i), 1.0 - i * 0.1, "rerank", text=big) for i in range(10)]
    budget = TokenBudget(max_context_tokens=5000, model="test")
    chosen = select_within_budget(hits, budget)
    assert 0 < len(chosen) < 10


def test_budget_dedups_identical_text():
    hits = [_hit("a", 1.0, "rerank", "same text"), _hit("b", 0.9, "rerank", "same text")]
    budget = TokenBudget(max_context_tokens=8000, model="test")
    chosen = select_within_budget(hits, budget)
    assert len(chosen) == 1


def test_lost_in_middle_puts_best_at_edges():
    hits = [_hit(str(i), 10 - i, "rerank") for i in range(5)]
    ordered = _order_for_lost_in_middle(hits)
    assert ordered[0].chunk.id == "0"
    assert ordered[-1].chunk.id == "1"
    assert ordered[len(ordered) // 2].chunk.id == "4"


def test_fake_reranker_orders_by_overlap():
    hits = [
        _hit("a", 0.1, "rrf", "compute the total sum"),
        _hit("b", 0.9, "rrf", "unrelated networking code"),
    ]
    ranked = FakeReranker().rerank("compute total", hits, top_n=2)
    assert ranked[0].chunk.id == "a"


def _build_retriever(tmp_path, config=None):
    data_dir = tmp_path / "data"
    vector = ChromaVectorStore(path=str(data_dir / "chroma"), collection="retr_test")
    emb = FakeEmbedder()
    Indexer(emb, vector, data_dir=str(data_dir)).index(ingest_path(FIXTURE))
    return HybridRetriever(
        embedder=emb,
        vector_store=vector,
        keyword_store=BM25KeywordStore(path=str(data_dir)),
        graph=NetworkxSymbolGraph(path=str(data_dir)),
        reranker=FakeReranker(),
        config=config or RetrieveConfig(),
    )


def test_hybrid_retrieval_finds_symbol(tmp_path):
    retr = _build_retriever(tmp_path)
    budget = TokenBudget(max_context_tokens=4000, model="test")
    result = retr.retrieve("top_level function add two numbers", budget)
    names = {c.symbol_name for c in result.chunks}
    assert "top_level" in names
    assert result.trace["dense"] >= 0
    assert result.trace["bm25"] >= 0
    assert "selected" in result.trace


def test_ablation_toggles_change_pipeline(tmp_path):
    retr = _build_retriever(tmp_path, config=RetrieveConfig(use_bm25=False, use_graph=False))
    budget = TokenBudget(max_context_tokens=4000, model="test")
    result = retr.retrieve("Service run", budget)
    assert "bm25" not in result.trace
    assert "graph_expanded" not in result.trace
