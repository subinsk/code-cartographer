"""In-memory ingestion job store.

Ingestion runs in a background thread; clients poll `GET /ingest/{id}`. The
completed `IngestResult` is retained so the indexer can consume it.
Single-process only, fine for the demo; a real deployment would use a durable
queue.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Literal

from src.common.logging import get_logger
from src.index.factory import make_embedder, make_vector_store
from src.index.indexer import Indexer
from src.ingest.models import IngestResult
from src.ingest.pipeline import ingest_source

log = get_logger("api.jobs")

JobStatus = Literal["queued", "running", "done", "error"]


@dataclass
class Job:
    id: str
    source: str
    mode: str
    status: JobStatus = "queued"
    stats: dict = field(default_factory=dict)
    error: str | None = None
    result: IngestResult | None = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, source: str, mode: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], source=source, mode=mode)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def run_async(self, job: Job) -> None:
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            result = ingest_source(job.source, job.mode)
            job.result = result

            embedder = make_embedder()
            vector = make_vector_store(dim=embedder.dim)
            index_stats = Indexer(embedder, vector).index(result)

            job.stats = {**result.stats, **vars(index_stats)}
            job.status = "done"

            from src.api import runtime

            runtime.reset()
            log.info("job.done", job_id=job.id, **job.stats)
        except Exception as e:
            job.status = "error"
            job.error = str(e)
            log.warning("job.error", job_id=job.id, error=str(e))


STORE = JobStore()
