"""Grounded synthesis: retrieved context -> LLM answer -> verified.

The synthesizer builds a TRUSTED system message + a CONTEXT-role message holding
the retrieved code (isolated as untrusted data) + the user question, calls the
70B model, then runs citation verification/repair and asserts the grounding
invariant before returning.
"""

from __future__ import annotations

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.metrics import QUERIES
from src.common.types import Chunk, Msg, Role
from src.generate.models import Answer
from src.generate.prompts import (
    SYNTHESIS_SYSTEM,
    build_context,
    build_user_prompt,
)
from src.generate.verify import assert_grounded, is_insufficient, verify_and_repair
from src.llm.interface import LLM

log = get_logger("generate.synthesize")


class Synthesizer:
    def __init__(self, llm: LLM, model: str | None = None) -> None:
        self.llm = llm
        self.model = model or get_settings().models.large

    def synthesize(
        self, question: str, chunks: list[Chunk], query_type: str = "factual"
    ) -> Answer:
        if not chunks:
            QUERIES.labels(query_type=query_type).inc()
            return Answer(
                text="NOT_FOUND: No relevant code or docs were retrieved for this question.",
                sufficient=False,
                context_chunks=[],
            )

        messages = [
            Msg(Role.SYSTEM, SYNTHESIS_SYSTEM),
            Msg(Role.CONTEXT, build_context(chunks)),
            Msg(Role.USER, build_user_prompt(question)),
        ]
        resp = self.llm.complete(
            self.model, messages, max_tokens=1024, temperature=0.0
        )
        raw = resp.text.strip()

        if is_insufficient(raw):
            QUERIES.labels(query_type=query_type).inc()
            return Answer(text=raw, sufficient=False, context_chunks=chunks)

        repaired, citations, dropped = verify_and_repair(raw, chunks)
        assert_grounded(citations, chunks)

        QUERIES.labels(query_type=query_type).inc()
        answer = Answer(
            text=repaired,
            citations=citations,
            dropped_citations=dropped,
            sufficient=True,
            context_chunks=chunks,
            trace={
                "model": self.model,
                "context_chunks": len(chunks),
                "citations": len(citations),
                "dropped_citations": len(dropped),
                "tokens": vars(resp.usage),
                "cached": resp.cached,
            },
        )
        if dropped:
            log.warning("synthesize.dropped_ungrounded_citations", count=len(dropped), dropped=dropped)
        return answer
