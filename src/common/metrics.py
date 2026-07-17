"""Prometheus metrics registry.

Central definitions so the LLM wrapper, retriever, and agent all increment the
same series and `/metrics` exposes them. Uses the default registry.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LLM_CALLS = Counter(
    "cc_llm_calls_total", "Groq calls made", ["model", "outcome"]
)
LLM_TOKENS = Counter(
    "cc_llm_tokens_total", "Tokens consumed", ["model", "kind"]
)
LLM_RATE_LIMIT = Counter(
    "cc_llm_rate_limit_total", "429 rate-limit responses seen", ["model"]
)
LLM_CACHE = Counter(
    "cc_llm_cache_total", "LLM cache lookups", ["result"]
)
ANSWER_CACHE = Counter(
    "cc_answer_cache_total", "Answer cache lookups", ["result"]
)
LLM_LATENCY = Histogram(
    "cc_llm_latency_seconds", "Groq call latency", ["model"]
)

QUERIES = Counter("cc_queries_total", "Questions answered", ["query_type"])
AGENT_HOPS = Histogram("cc_agent_hops", "Reflection hops per query")
RETRIEVAL_LATENCY = Histogram(
    "cc_retrieval_latency_seconds", "Retrieval latency", ["stage"]
)
FAITHFULNESS = Gauge(
    "cc_faithfulness_rolling", "Rolling faithfulness on eval sample"
)
