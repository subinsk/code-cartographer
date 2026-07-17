"""Indexer: turns an IngestResult into a searchable index.

Embeds chunks (pinned model), upserts to the vector store, indexes BM25, builds
the symbol graph, and writes the manifest. Incremental by blob hash: on
re-index, only CHANGED/NEW files are re-embedded; deleted files are purged;
unchanged files are skipped entirely (embedding is the expensive step). The BM25
index and symbol graph are cheap, so they are rebuilt from the full result to
stay trivially consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.logging import get_logger
from src.index.bm25_store import BM25KeywordStore
from src.index.graph import build_graph
from src.index.manifest import Manifest
from src.ingest.models import IngestResult

log = get_logger("index.indexer")


@dataclass
class IndexStats:
    changed_files: int = 0
    deleted_files: int = 0
    skipped_files: int = 0
    embedded_chunks: int = 0
    total_chunks: int = 0
    total_symbols: int = 0


class Indexer:
    def __init__(self, embedder, vector_store, keyword_store=None, data_dir: str | None = None):
        self.embedder = embedder
        self.vector = vector_store
        self.data_dir = data_dir
        self.keyword = keyword_store or BM25KeywordStore(path=data_dir)

    def index(self, result: IngestResult, force: bool = False) -> IndexStats:
        manifest = Manifest.load(self.data_dir)

        if not force:
            manifest.assert_model(self.embedder.model_id)
        elif manifest.embedding_model_id and manifest.embedding_model_id != self.embedder.model_id:
            log.warning("indexer.model_change_forced_rebuild")
            manifest = Manifest()

        old_files = {} if force else dict(manifest.files)
        new_files = {f.path: f.blob_hash for f in result.files}

        changed = {p for p, h in new_files.items() if old_files.get(p) != h}
        deleted = {p for p in old_files if p not in new_files}

        stats = IndexStats(
            changed_files=len(changed),
            deleted_files=len(deleted),
            skipped_files=len(new_files) - len(changed),
            total_chunks=len(result.chunks),
            total_symbols=len(result.symbols),
        )

        for path in deleted | changed:
            self.vector.delete_by_file(path)

        changed_chunks = [c for f in result.files if f.path in changed for c in f.chunks]
        if changed_chunks:
            vectors = self.embedder.embed([c.text for c in changed_chunks])
            self.vector.upsert(changed_chunks, vectors)
            stats.embedded_chunks = len(changed_chunks)

        self.keyword = BM25KeywordStore(path=self.data_dir)
        self.keyword.index(result.chunks)
        build_graph(result, path=self.data_dir)

        manifest.embedding_model_id = self.embedder.model_id
        manifest.embedding_dim = self.embedder.dim
        manifest.files = new_files
        manifest.repo_root = result.repo_root
        manifest.chunk_count = len(result.chunks)
        manifest.symbol_count = len(result.symbols)
        manifest.save(self.data_dir)

        log.info("indexer.done", **vars(stats))
        return stats
