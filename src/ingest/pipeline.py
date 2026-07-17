"""Ingestion orchestrator: acquire -> filter -> parse/chunk -> collect.

Deterministic: files are processed in sorted path order, chunk ids derive from
file+symbol+span+blob_hash, so re-ingesting an unchanged repo yields an
identical result. Indexing and the symbol graph are built on top of this result.
"""

from __future__ import annotations

from pathlib import Path

from src.common.logging import get_logger
from src.ingest.acquire import acquire
from src.ingest.chunker import chunk_file
from src.ingest.docs import chunk_doc
from src.ingest.filters import FileRecord, discover
from src.ingest.models import ChunkedFile, IngestResult

log = get_logger("ingest.pipeline")


def ingest_path(root: Path) -> IngestResult:
    """Ingest an already-on-disk repo directory."""
    records, fstats = discover(root)
    result = IngestResult(repo_root=str(root))

    parse_errors = 0
    for rec in records:
        try:
            cf = _process_file(rec)
        except Exception as e:
            parse_errors += 1
            log.warning("ingest.file_failed", file=rec.path, error=str(e))
            continue
        result.files.append(cf)

    result.stats = {
        "files_kept": fstats.kept,
        "files_skipped_dir": fstats.skipped_dir,
        "files_skipped_binary": fstats.skipped_binary,
        "files_skipped_size": fstats.skipped_size,
        "files_skipped_ext": fstats.skipped_ext,
        "files_skipped_vendored": fstats.skipped_vendored,
        "parse_errors": parse_errors,
        "chunks": len(result.chunks),
        "symbols": len(result.symbols),
    }
    log.info("ingest.done", **result.stats)
    return result


def ingest_source(source: str, mode: str = "git") -> IngestResult:
    """Acquire (clone/local) then ingest."""
    root = acquire(source, mode)
    return ingest_path(root)


def _process_file(rec: FileRecord) -> ChunkedFile:
    data = Path(rec.abs_path).read_bytes()
    if rec.is_doc:
        return chunk_doc(rec, data)
    return chunk_file(rec, data)
