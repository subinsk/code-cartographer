"""Citation extraction + verification/repair.

Hard invariant: every citation the system emits must resolve to a chunk
that was in the retrieved context for THIS answer. Any citation that doesn't is
REMOVED from the answer text (repair) and recorded as dropped, the system never
emits a `file:line` it didn't retrieve.

A lightweight lexical support score (overlap between the citing sentence and the
cited chunk) flags weakly-grounded claims; the LLM-judge faithfulness metric
lives in the eval harness.
"""

from __future__ import annotations

import re

from src.common.types import Chunk
from src.generate.models import Citation
from src.generate.prompts import INSUFFICIENT_PREFIX
from src.index.tokenize import tokenize

_CITATION = re.compile(r"\[([^\]\s]+?):(\d+)(?:-(\d+))?\]")


def extract_citations(text: str) -> list[tuple[str, str, int, int]]:
    """Return (raw, file, start, end) for each [path:start-end] marker."""
    out: list[tuple[str, str, int, int]] = []
    for m in _CITATION.finditer(text):
        file = m.group(1)
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        out.append((m.group(0), file, start, end))
    return out


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start <= b_end and b_start <= a_end


def _resolve(file: str, start: int, end: int, chunks: list[Chunk]) -> Chunk | None:
    """Find a retrieved chunk in the same file whose span overlaps the citation."""
    best: Chunk | None = None
    for c in chunks:
        if c.file != file:
            continue
        if _spans_overlap(start, end, c.start_line, c.end_line):
            if best is None or (c.end_line - c.start_line) < (best.end_line - best.start_line):
                best = c
    return best


def _sentence_for(text: str, raw_citation: str) -> str:
    idx = text.find(raw_citation)
    if idx < 0:
        return text
    start = text.rfind(".", 0, idx) + 1
    end = text.find(".", idx)
    end = end if end >= 0 else len(text)
    return text[start:end]


def _support(sentence: str, chunk: Chunk) -> float:
    s = set(tokenize(sentence))
    c = set(tokenize(chunk.text))
    if not s:
        return 0.0
    return len(s & c) / len(s)


def is_insufficient(text: str) -> bool:
    return text.strip().startswith(INSUFFICIENT_PREFIX)


def verify_and_repair(
    answer_text: str, retrieved: list[Chunk]
) -> tuple[str, list[Citation], list[str]]:
    """Return (repaired_text, valid_citations, dropped_raw).

    Ungrounded citation markers are stripped from the text; grounded ones are
    kept and resolved to their chunk with a support score."""
    valid: list[Citation] = []
    dropped: list[str] = []
    seen_labels: set[str] = set()
    repaired = answer_text

    for raw, file, start, end in extract_citations(answer_text):
        chunk = _resolve(file, start, end, retrieved)
        if chunk is None:
            repaired = repaired.replace(raw, "")
            dropped.append(raw)
            continue
        label = chunk.citation
        if label in seen_labels:
            continue
        seen_labels.add(label)
        valid.append(
            Citation(
                file=chunk.file,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                chunk_id=chunk.id,
                support=round(_support(_sentence_for(answer_text, raw), chunk), 3),
            )
        )

    repaired = re.sub(r"[ \t]{2,}", " ", repaired).replace(" .", ".").strip()
    return repaired, valid, dropped


def assert_grounded(citations: list[Citation], retrieved: list[Chunk]) -> None:
    """Fail-closed guard: assert before returning to a client."""
    retrieved_ids = {c.id for c in retrieved}
    for cit in citations:
        if cit.chunk_id not in retrieved_ids:
            raise AssertionError(
                f"Ungrounded citation {cit.label} (chunk {cit.chunk_id}) not in "
                "retrieved context, grounding invariant violated."
            )
