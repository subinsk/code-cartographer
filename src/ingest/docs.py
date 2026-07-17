"""Markdown / reStructuredText chunking by heading hierarchy.

Docs are split at heading boundaries; each chunk keeps its heading path (e.g.
["README", "Installation", "From source"]) as metadata so retrieval and
citations can reference the section. A long section is further split by the same
token budget as code, preserving the heading path in each part.
"""

from __future__ import annotations

import re

from src.common.types import Chunk, SymbolKind
from src.ingest.chunker import MAX_CHUNK_TOKENS
from src.ingest.filters import FileRecord
from src.ingest.models import ChunkedFile
from src.llm.tokens import estimate_tokens

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_RST_UNDERLINE = re.compile(r"^([=\-`:'\"~^_*+#])\1{2,}\s*$")


def chunk_doc(record: FileRecord, data: bytes) -> ChunkedFile:
    cf = ChunkedFile(path=record.path, language=record.language, blob_hash=record.blob_hash)
    text = data.decode("utf-8", "replace")
    lines = text.split("\n")

    if record.language == "rst":
        sections = _split_rst(lines)
    else:
        sections = _split_markdown(lines)

    for heading_path, start, end in sections:
        body = "\n".join(lines[start - 1 : end]).strip("\n")
        if not body.strip():
            continue
        for piece_text, s, e in _split_section(lines, start, end, heading_path):
            cf.chunks.append(
                Chunk(
                    file=record.path,
                    start_line=s,
                    end_line=e,
                    language=record.language,
                    text=piece_text,
                    blob_hash=record.blob_hash,
                    symbol_name=heading_path[-1] if heading_path else None,
                    symbol_kind=SymbolKind.DOC_SECTION.value,
                    heading_path=list(heading_path),
                )
            )
    return cf


def _split_markdown(lines: list[str]) -> list[tuple[list[str], int, int]]:
    """Return (heading_path, start_line, end_line) sections, 1-indexed inclusive."""
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    for i, line in enumerate(lines, start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _MD_HEADING.match(line)
        if m:
            headings.append((len(m.group(1)), i, m.group(2).strip()))

    if not headings:
        return [([], 1, len(lines))]

    sections: list[tuple[list[str], int, int]] = []
    if headings[0][1] > 1:
        sections.append(([], 1, headings[0][1] - 1))

    stack: list[tuple[int, str]] = []
    for idx, (level, line_no, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = [t for _, t in stack]
        end = (headings[idx + 1][1] - 1) if idx + 1 < len(headings) else len(lines)
        sections.append((list(path), line_no, end))
    return sections


def _split_rst(lines: list[str]) -> list[tuple[list[str], int, int]]:
    headings: list[tuple[int, str]] = []
    for i in range(1, len(lines)):
        if _RST_UNDERLINE.match(lines[i]) and lines[i - 1].strip():
            if len(lines[i].strip()) >= len(lines[i - 1].strip()) - 1:
                headings.append((i, lines[i - 1].strip()))
    if not headings:
        return [([], 1, len(lines))]

    sections: list[tuple[list[str], int, int]] = []
    if headings[0][0] > 1:
        sections.append(([], 1, headings[0][0] - 2))
    for idx, (line_no, title) in enumerate(headings):
        start = line_no - 1
        end = (headings[idx + 1][0] - 2) if idx + 1 < len(headings) else len(lines)
        sections.append(([title], start, end))
    return sections


def _split_section(
    lines: list[str], start: int, end: int, heading_path: list[str]
) -> list[tuple[str, int, int]]:
    full = "\n".join(lines[start - 1 : end])
    if estimate_tokens(full) <= MAX_CHUNK_TOKENS:
        return [(full, start, end)]

    prefix = (" > ".join(heading_path) + "\n\n") if heading_path else ""
    prefix_tokens = estimate_tokens(prefix)
    budget = max(100, MAX_CHUNK_TOKENS - prefix_tokens)
    parts: list[tuple[str, int, int]] = []
    cur = start
    while cur <= end:
        win_end = cur
        while win_end < end:
            if estimate_tokens("\n".join(lines[cur - 1 : win_end])) >= budget:
                break
            win_end += 1
        piece = "\n".join(lines[cur - 1 : win_end])
        parts.append((prefix + piece, cur, win_end))
        if win_end >= end:
            break
        cur = win_end + 1
    return parts
