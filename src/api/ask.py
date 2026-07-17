"""Query orchestration for /ask: retrieve -> synthesize -> verify.

The self-reflective agent loop wraps this; the SSE contract (token / citations /
trace / done events) stays the same.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

from src.api import runtime
from src.common.metrics import ANSWER_CACHE
from src.common.types import RetrievalResult
from src.generate.models import Answer


@dataclass
class AskOutcome:
    answer: Answer
    retrieval: RetrievalResult


def answer_question(question: str) -> AskOutcome:
    """Drive the self-reflective agent loop (route -> plan -> retrieve ->
    reflect -> synthesize). Repeated identical questions against the SAME index
    are served from the answer cache to save
    latency and Groq quota."""
    cache = runtime.answer_cache()
    key = question.strip()
    if key in cache:
        ANSWER_CACHE.labels(result="hit").inc()
        return cache[key]
    ANSWER_CACHE.labels(result="miss").inc()

    agent = runtime.get_agent()
    answer = agent.run(question, runtime.large_budget())
    outcome = AskOutcome(answer=answer, retrieval=RetrievalResult(chunks=answer.context_chunks))
    cache[key] = outcome
    return outcome


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def sse_events(question: str) -> Iterator[str]:
    """Stream the verified answer, then citations + agent trace.

    We synthesize and verify fully BEFORE streaming so only grounded citations
    are ever emitted; prose is then streamed word-by-word for UX."""
    outcome = answer_question(question)
    answer = outcome.answer

    for word in answer.text.split(" "):
        yield _sse("token", {"text": word + " "})

    yield _sse(
        "citations",
        {
            "citations": [
                {
                    "label": c.label,
                    "file": c.file,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "support": c.support,
                    "chunk_id": c.chunk_id,
                }
                for c in answer.citations
            ],
            "dropped": answer.dropped_citations,
        },
    )
    yield _sse(
        "trace",
        {
            "sufficient": answer.sufficient,
            "retrieval": outcome.retrieval.trace,
            "generation": answer.trace,
        },
    )
    yield _sse("done", {})
