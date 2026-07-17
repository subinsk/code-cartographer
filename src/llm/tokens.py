"""Token estimation.

Groq's Llama models don't expose a local tokenizer as reliably as tiktoken does
for OpenAI, and we don't want to pull a heavy dependency just to pre-flight a
budget check. We use a conservative character-based heuristic for PRE-flight
budgeting and rely on the API's returned `usage` for accurate POST-hoc
accounting. The heuristic intentionally over-estimates slightly so the budgeter
never blows past a real limit.
"""

from __future__ import annotations

from src.common.types import Msg

_CHARS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return int(len(text) / _CHARS_PER_TOKEN) + 1


def estimate_messages_tokens(messages: list[Msg]) -> int:
    return sum(estimate_tokens(m.content) + 4 for m in messages)
