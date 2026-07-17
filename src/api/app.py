"""FastAPI application.

Exposes /healthz (with a vector-store reachability probe), /metrics, and the
/ingest, /ask, /onboard, and /symbol endpoints plus the demo UI and source
viewer.
"""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.jobs import STORE
from src.api.schemas import (
    AskRequest,
    HealthResponse,
    IngestJob,
    IngestRequest,
    OnboardRequest,
)
from src.common.config import get_settings
from src.common.logging import get_logger

log = get_logger("api")

app = FastAPI(
    title="CodeCartographer",
    version="0.1.0",
    description="Agentic, citation-grounded codebase knowledge-transfer assistant",
)

_WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@app.get("/")
def index():
    """Serve the single-file demo UI (chat + citations + trace + graph)."""
    from fastapi.responses import FileResponse, HTMLResponse

    page = _WEB_DIR / "index.html"
    if page.is_file():
        return FileResponse(str(page))
    return HTMLResponse("<h1>CodeCartographer</h1><p>UI not found.</p>")


def _vector_store_reachable() -> bool:
    """Cheap liveness probe for the configured vector backend.

    Chroma is local: a writable data dir means reachable. Qdrant is a service:
    ping its readiness endpoint. Kept dependency-light (no heavy client imports
    here).
    """
    settings = get_settings()
    try:
        if settings.vector_backend == "chroma":
            p = Path(settings.chroma_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p.is_dir()
        if settings.vector_backend == "qdrant":
            r = httpx.get(f"{settings.qdrant_url}/readyz", timeout=2.0)
            return r.status_code == 200
    except Exception as e:
        log.warning("vector_store.probe_failed", error=str(e))
        return False
    return False


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=app.version,
        vector_backend=settings.vector_backend,
        vector_store_reachable=_vector_store_reachable(),
    )


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/source")
def source(file: str, start: int = 1, end: int = 0):
    """Return source lines for a citation so the UI can open exact lines.

    Resolves within the indexed repo root only, no path traversal outside it."""
    from pathlib import Path

    from src.index.manifest import Manifest

    root = Path(Manifest.load().repo_root or ".").resolve()
    target = (root / file).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(404, f"Source not found: {file}")
    lines = target.read_text(encoding="utf-8", errors="replace").split("\n")
    end = end or len(lines)
    start = max(1, start)
    end = min(len(lines), max(start, end))
    return {
        "file": file,
        "start": start,
        "end": end,
        "lines": lines[start - 1 : end],
    }


@app.post("/ingest", response_model=IngestJob, status_code=202)
def ingest(req: IngestRequest) -> IngestJob:
    """Kick off ingestion (clone/local -> filter -> AST chunk). Runs in the
    background; poll GET /ingest/{id} for status + stats."""
    job = STORE.create(req.source, req.mode)
    STORE.run_async(job)
    return IngestJob(id=job.id, status=job.status, source=job.source, stats=job.stats)


@app.get("/ingest/{job_id}", response_model=IngestJob)
def ingest_status(job_id: str) -> IngestJob:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, f"No ingestion job {job_id}")
    stats = dict(job.stats)
    if job.error:
        stats["error"] = job.error
    return IngestJob(id=job.id, status=job.status, source=job.source, stats=stats)


@app.post("/ask")
def ask(req: AskRequest):
    """Answer a question with grounded, verified citations, streamed via SSE."""
    from fastapi.responses import StreamingResponse

    from src.api import runtime
    from src.api.ask import sse_events

    if not runtime.get_context().ready:
        raise HTTPException(409, "No index yet, POST /ingest a repo first.")

    return StreamingResponse(
        sse_events(req.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/onboard")
def onboard(req: OnboardRequest):
    """Generate an ordered, cited onboarding reading path from the symbol graph."""
    from src.api import runtime

    if not runtime.get_context().ready:
        raise HTTPException(409, "No index yet, POST /ingest a repo first.")
    gen = runtime.get_onboarding_generator()
    return gen.generate(req.role_or_goal).to_dict()


@app.get("/symbol/{symbol_id:path}")
def symbol(symbol_id: str):
    """Symbol details + graph neighbors (callers/callees/definitions) for the
    UI's graph explorer."""
    from src.common.types import EdgeKind
    from src.index.graph import NetworkxSymbolGraph

    graph = NetworkxSymbolGraph()
    sym = graph.get(symbol_id)
    if sym is None:
        raise HTTPException(404, f"No symbol {symbol_id}")

    def _pack(s):
        return {
            "id": s.id, "name": s.name, "kind": s.kind, "file": s.file,
            "start_line": s.start_line, "end_line": s.end_line,
        }

    return {
        "symbol": _pack(sym),
        "defines": [_pack(s) for s in graph.neighbors(symbol_id, {EdgeKind.DEFINES})],
        "calls": [_pack(s) for s in graph.neighbors(symbol_id, {EdgeKind.CALLS})],
    }
