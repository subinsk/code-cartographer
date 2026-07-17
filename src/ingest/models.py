"""Ingestion-specific record types (the graph itself is built during indexing)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.common.types import Chunk, Symbol


@dataclass
class ImportRef:
    file: str
    module: str


@dataclass
class CallRef:
    """A best-effort call site: `caller` (symbol id) invokes something named
    `callee_name`. Resolution to a concrete symbol happens during graph
    build."""

    caller: str
    callee_name: str
    file: str


@dataclass
class ChunkedFile:
    path: str
    language: str
    blob_hash: str = ""
    chunks: list[Chunk] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[ImportRef] = field(default_factory=list)
    calls: list[CallRef] = field(default_factory=list)


@dataclass
class IngestResult:
    repo_root: str
    files: list[ChunkedFile] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def chunks(self) -> list[Chunk]:
        return [c for f in self.files for c in f.chunks]

    @property
    def symbols(self) -> list[Symbol]:
        return [s for f in self.files for s in f.symbols]
