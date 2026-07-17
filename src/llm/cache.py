"""Disk-backed LLM response cache, keyed by (model, prompt-hash).

Repeated identical calls (common in eval runs and reflection loops) must not
burn Groq quota. The cache is deterministic and content-addressed: same model +
same messages + same params => same key => cached response returned instantly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.common.types import LLMResponse, Msg, Usage


def cache_key(model: str, messages: list[Msg], max_tokens: int, temperature: float) -> str:
    payload = {
        "model": model,
        "messages": [(m.role.value, m.content) for m in messages],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, cache_dir: str, enabled: bool = True) -> None:
        self.enabled = enabled
        self.dir = Path(cache_dir)
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        if not self.enabled:
            return None
        p = self._path(key)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        u = data.get("usage", {})
        return LLMResponse(
            text=data["text"],
            model=data["model"],
            usage=Usage(**u) if u else Usage(),
            cached=True,
            raw=data.get("raw", {}),
        )

    def put(self, key: str, resp: LLMResponse) -> None:
        if not self.enabled:
            return
        data = {
            "text": resp.text,
            "model": resp.model,
            "usage": vars(resp.usage),
            "raw": resp.raw,
        }
        self._path(key).write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
