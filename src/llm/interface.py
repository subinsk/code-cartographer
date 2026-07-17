"""The `LLM` interface.

`retrieve/`, `agent/`, and `generate/` depend on THIS Protocol, never on the
concrete Groq client or on httpx. That keeps them testable with a fake LLM.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.types import LLMResponse, Msg


@runtime_checkable
class LLM(Protocol):
    def complete(
        self,
        model: str,
        messages: list[Msg],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        tools: list | None = None,
    ) -> LLMResponse:
        """Single completion. Implementations handle backoff on 429, token
        accounting, response caching, and untrusted-content role separation."""
        ...
