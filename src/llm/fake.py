"""A deterministic fake `LLM` for tests and eval fixtures.

Lets retrieve/agent/generate be tested without touching Groq (: components
depend on the LLM interface, not the concrete client).
"""

from __future__ import annotations

from collections.abc import Callable

from src.common.types import LLMResponse, Msg, Usage


class FakeLLM:
    """Returns scripted responses. `responder` maps (model, messages) -> text."""

    def __init__(self, responder: Callable[[str, list[Msg]], str] | None = None) -> None:
        self.responder = responder or (lambda model, msgs: "OK")
        self.calls: list[tuple[str, list[Msg]]] = []

    def complete(
        self,
        model: str,
        messages: list[Msg],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        tools: list | None = None,
    ) -> LLMResponse:
        self.calls.append((model, messages))
        text = self.responder(model, messages)
        return LLMResponse(
            text=text,
            model=model,
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            cached=False,
        )
