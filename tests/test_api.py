import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def test_healthz_ok():
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"] == "0.1.0"
    assert body["vector_store_reachable"] is True


def test_metrics_exposed():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "cc_llm_calls_total" in r.text


def test_endpoints_require_index_before_use():
    from src.api import runtime

    runtime.reset()
    assert client.post("/onboard", json={"role_or_goal": "x"}).status_code == 409


def test_symbol_unknown_returns_404():
    assert client.get("/symbol/nope.py::Nothing").status_code == 404


def test_ingest_local_end_to_end():
    """Ingest the fixture repo as a local path through the API and confirm the
    job completes with sensible chunk/symbol stats."""
    r = client.post("/ingest", json={"source": str(FIXTURE), "mode": "local"})
    assert r.status_code == 202
    job_id = r.json()["id"]

    for _ in range(600):
        s = client.get(f"/ingest/{job_id}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.2)

    assert s["status"] == "done", s
    assert s["stats"]["chunks"] > 0
    assert s["stats"]["symbols"] > 0
    assert s["stats"]["files_skipped_vendored"] >= 1
    assert s["stats"]["embedded_chunks"] > 0


def test_ingest_status_404_for_unknown_job():
    assert client.get("/ingest/deadbeef").status_code == 404
