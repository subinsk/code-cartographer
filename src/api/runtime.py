"""Lazily-built, shared runtime singletons for the query path.

Loading the embedder, reranker, and stores is expensive, so they're built once
on first use and reused across requests. `reset()` is called after an ingest so
the next query picks up the refreshed index/manifest.
"""

from __future__ import annotations

import threading

from src.common.config import get_settings
from src.common.types import TokenBudget
from src.generate.synthesize import Synthesizer
from src.index.factory import IndexContext, load_context, make_retriever
from src.llm.client import GroqClient

_lock = threading.Lock()
_ctx: IndexContext | None = None
_retriever = None
_synth: Synthesizer | None = None
_llm: GroqClient | None = None
_agent = None
_answer_cache: dict[str, object] = {}


def reset() -> None:
    global _ctx, _retriever, _synth, _agent
    with _lock:
        _ctx = None
        _retriever = None
        _synth = None
        _agent = None
        _answer_cache.clear()


def answer_cache() -> dict:
    return _answer_cache


def get_context() -> IndexContext:
    global _ctx
    with _lock:
        if _ctx is None:
            _ctx = load_context()
        return _ctx


def get_retriever():
    global _retriever
    with _lock:
        if _retriever is None:
            ctx = _ctx or load_context()
            _retriever = make_retriever(ctx)
        return _retriever


def get_synthesizer() -> Synthesizer:
    global _synth, _llm
    with _lock:
        if _synth is None:
            _llm = _llm or GroqClient()
            _synth = Synthesizer(_llm)
        return _synth


def get_agent():
    global _agent
    with _lock:
        if _agent is None:
            from src.agent.loop import AgentLoop

            ctx = _ctx or load_context()
            retriever = _retriever or make_retriever(ctx)
            _synth_local = _synth or Synthesizer(GroqClient())
            _agent = AgentLoop(_synth_local.llm, retriever, _synth_local)
        return _agent


def get_onboarding_generator():
    from src.generate.onboarding import OnboardingGenerator

    return OnboardingGenerator(get_context().graph)


def large_budget() -> TokenBudget:
    s = get_settings()
    return TokenBudget(max_context_tokens=s.budgets.large_context_tokens, model=s.models.large)
