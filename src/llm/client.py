"""Groq LLM client.

This is the ONLY place Groq specifics live: base-URL swap, model routing,
exponential backoff on 429, disk response cache, and token accounting. Callers
in retrieve/agent/generate see only the `LLM` Protocol.

Untrusted retrieved content never reaches this layer as a system message -
`Msg.to_api()` wraps CONTEXT-role messages in a data envelope.
"""

from __future__ import annotations

import time

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.common.config import Settings, get_settings
from src.common.logging import get_logger
from src.common.metrics import (
    LLM_CACHE,
    LLM_CALLS,
    LLM_LATENCY,
    LLM_RATE_LIMIT,
    LLM_TOKENS,
)
from src.common.types import LLMResponse, Msg, Usage
from src.llm.cache import ResponseCache, cache_key

log = get_logger("llm.client")


class RateLimitError(Exception):
    """Raised on HTTP 429 so tenacity retries with backoff."""


class GroqError(Exception):
    """Non-retryable Groq API error."""


class GroqClient:
    """Concrete `LLM`. Construct once and share; it is thread-safe for the
    simple request/response use here (httpx.Client is thread-safe)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache = ResponseCache(
            self.settings.llm_cache_dir, enabled=self.settings.llm_cache_enabled
        )
        self._client = httpx.Client(
            base_url=self.settings.groq_base_url,
            timeout=self.settings.groq_timeout_s,
            headers={
                "Authorization": f"Bearer {self.settings.groq_api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> GroqClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def complete(
        self,
        model: str,
        messages: list[Msg],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        tools: list | None = None,
    ) -> LLMResponse:
        key = cache_key(model, messages, max_tokens, temperature)
        cached = self.cache.get(key)
        if cached is not None:
            LLM_CACHE.labels(result="hit").inc()
            log.debug("llm.cache_hit", model=model)
            return cached
        LLM_CACHE.labels(result="miss").inc()

        resp = self._call_with_backoff(model, messages, max_tokens, temperature, tools)

        self.cache.put(key, resp)
        return resp

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _call_with_backoff(
        self,
        model: str,
        messages: list[Msg],
        max_tokens: int,
        temperature: float,
        tools: list | None,
    ) -> LLMResponse:
        if not self.settings.groq_api_key:
            raise GroqError(
                "GROQ_API_KEY is not set. Export it or add it to .env "
                "(see .env.example)."
            )

        body: dict = {
            "model": model,
            "messages": [m.to_api() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools

        start = time.perf_counter()
        try:
            r = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            LLM_CALLS.labels(model=model, outcome="network_error").inc()
            raise GroqError(f"Groq request failed: {e}") from e
        finally:
            LLM_LATENCY.labels(model=model).observe(time.perf_counter() - start)

        if r.status_code == 429:
            LLM_RATE_LIMIT.labels(model=model).inc()
            LLM_CALLS.labels(model=model, outcome="rate_limited").inc()
            retry_after = r.headers.get("retry-after")
            log.warning("llm.rate_limited", model=model, retry_after=retry_after)
            raise RateLimitError("429 from Groq")

        if r.status_code >= 400:
            LLM_CALLS.labels(model=model, outcome="error").inc()
            raise GroqError(f"Groq {r.status_code}: {r.text[:500]}")

        data = r.json()
        text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage", {}) or {}
        usage = Usage(
            prompt_tokens=u.get("prompt_tokens", 0),
            completion_tokens=u.get("completion_tokens", 0),
            total_tokens=u.get("total_tokens", 0),
        )

        LLM_CALLS.labels(model=model, outcome="ok").inc()
        LLM_TOKENS.labels(model=model, kind="prompt").inc(usage.prompt_tokens)
        LLM_TOKENS.labels(model=model, kind="completion").inc(usage.completion_tokens)
        log.info(
            "llm.complete",
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

        return LLMResponse(text=text, model=model, usage=usage, cached=False, raw=data)
