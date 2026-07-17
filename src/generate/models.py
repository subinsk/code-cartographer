"""Generation-side types: citations and answers."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.common.types import Chunk


@dataclass
class Citation:
    """A verified citation: a `file:start-end` reference that resolves to a
    chunk that was actually in the retrieved context."""

    file: str
    start_line: int
    end_line: int
    chunk_id: str
    support: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.file}:{self.start_line}-{self.end_line}"


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    dropped_citations: list[str] = field(default_factory=list)
    sufficient: bool = True
    trace: dict = field(default_factory=dict)
    context_chunks: list[Chunk] = field(default_factory=list)
