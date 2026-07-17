"""SSE /ask plumbing test with a monkeypatched runtime (no Groq, no models)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import runtime
from src.api.app import app
from src.generate.synthesize import Synthesizer
from src.index.bm25_store import BM25KeywordStore
from src.index.chroma_store import ChromaVectorStore
from src.index.factory import IndexContext
from src.index.fake_embedder import FakeEmbedder
from src.index.graph import NetworkxSymbolGraph
from src.index.indexer import Indexer
from src.index.manifest import Manifest
from src.ingest.pipeline import ingest_path
from src.llm.fake import FakeLLM
from src.retrieve.hybrid import HybridRetriever
from src.retrieve.reranker import FakeReranker

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _wire_runtime(tmp_path):
    data_dir = tmp_path / "data"
    vector = ChromaVectorStore(path=str(data_dir / "chroma"), collection="sse_test")
    emb = FakeEmbedder()
    Indexer(emb, vector, data_dir=str(data_dir)).index(ingest_path(FIXTURE))

    retriever = HybridRetriever(
        embedder=emb,
        vector_store=vector,
        keyword_store=BM25KeywordStore(path=str(data_dir)),
        graph=NetworkxSymbolGraph(path=str(data_dir)),
        reranker=FakeReranker(),
    )
    synth = Synthesizer(
        FakeLLM(lambda model, msgs: "top_level adds two numbers [app.py:10-13]."),
        model="fake-70b",
    )
    ctx = IndexContext(emb, vector, BM25KeywordStore(path=str(data_dir)),
                       NetworkxSymbolGraph(path=str(data_dir)), Manifest(chunk_count=29))

    runtime._ctx = ctx
    runtime._retriever = retriever
    runtime._synth = synth


def test_ask_returns_sse_with_citations_and_trace(tmp_path):
    _wire_runtime(tmp_path)
    client = TestClient(app)
    r = client.post("/ask", json={"question": "what does top_level do?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    body = r.text
    assert "event: token" in body
    assert "event: citations" in body
    assert "event: trace" in body
    assert "event: done" in body
    assert "top_level" in body
    runtime.reset()


def test_answer_cache_serves_repeats(tmp_path):
    """A repeated identical question hits the answer cache (no re-synthesis)."""
    _wire_runtime(tmp_path)
    from src.api.ask import answer_question

    o1 = answer_question("what does top_level do?")
    o2 = answer_question("what does top_level do?")
    assert o1 is o2
    o3 = answer_question("what does helper do?")
    assert o3 is not o1
    runtime.reset()


def test_ask_without_index_returns_409(tmp_path):
    runtime.reset()
    runtime._ctx = IndexContext(
        FakeEmbedder(),
        ChromaVectorStore(path=str(tmp_path / "empty_chroma"), collection="empty_test"),
        BM25KeywordStore(path=str(tmp_path / "empty")),
        NetworkxSymbolGraph(path=str(tmp_path / "empty")),
        Manifest(chunk_count=0),
    )
    client = TestClient(app)
    r = client.post("/ask", json={"question": "x"})
    assert r.status_code == 409
    runtime.reset()
