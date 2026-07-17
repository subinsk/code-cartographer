"""UI serving, /source viewer (with traversal guard), /onboard."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import runtime
from src.api.app import app
from src.index.chroma_store import ChromaVectorStore
from src.index.fake_embedder import FakeEmbedder
from src.index.indexer import Indexer
from src.ingest.pipeline import ingest_path

client = TestClient(app)
FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _index_fixture():
    """Index the fixture into the (isolated) default data dir so /source and
    /onboard have a manifest + graph to read."""
    vector = ChromaVectorStore(collection="ui_endpoints")
    Indexer(FakeEmbedder(), vector).index(ingest_path(FIXTURE), force=True)
    runtime.reset()


def test_ui_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "CodeCartographer" in r.text
    assert "Agent trace" in r.text


def test_source_viewer_returns_lines():
    _index_fixture()
    r = client.get("/source", params={"file": "app.py", "start": 9, "end": 11})
    assert r.status_code == 200
    body = r.json()
    assert body["start"] == 9 and body["end"] == 11
    assert any("top_level" in ln for ln in body["lines"])


def test_source_viewer_blocks_path_traversal():
    _index_fixture()
    r = client.get("/source", params={"file": "../../conftest.py", "start": 1, "end": 2})
    assert r.status_code == 404


def test_onboard_returns_cited_path():
    _index_fixture()
    r = client.post("/onboard", json={"role_or_goal": "new backend dev"})
    assert r.status_code == 200
    body = r.json()
    assert body["steps"]
    assert all(":" in s["citation"] for s in body["steps"])
    runtime.reset()


def test_metrics_has_observability_series():
    r = client.get("/metrics")
    for series in ("cc_queries_total", "cc_agent_hops", "cc_llm_cache_total", "cc_llm_rate_limit_total"):
        assert series in r.text
