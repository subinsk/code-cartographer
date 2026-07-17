import tempfile

import httpx
import respx

from src.common.config import Settings
from src.common.types import Msg, Role
from src.llm.client import GroqClient
from src.llm.fake import FakeLLM


def _settings(tmp: str) -> Settings:
    return Settings(
        groq_api_key="test-key",
        llm_cache_dir=tmp,
        llm_cache_enabled=True,
        groq_base_url="https://api.groq.com/openai/v1",
    )


def _ok_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "hello from groq"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        },
    )


@respx.mock
def test_round_trip_and_cache_on_repeat():
    """A Groq round-trip succeeds through the wrapper and the repeat call is
    served from cache without a second HTTP request."""
    with tempfile.TemporaryDirectory() as tmp:
        route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=_ok_response()
        )
        client = GroqClient(_settings(tmp))
        msgs = [Msg(Role.USER, "hi")]

        first = client.complete("llama-3.1-8b-instant", msgs)
        assert first.text == "hello from groq"
        assert first.cached is False
        assert first.usage.total_tokens == 13
        assert route.call_count == 1

        second = client.complete("llama-3.1-8b-instant", msgs)
        assert second.text == "hello from groq"
        assert second.cached is True
        assert route.call_count == 1
        client.close()


@respx.mock
def test_backoff_retries_on_429():
    with tempfile.TemporaryDirectory() as tmp:
        route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(429, headers={"retry-after": "1"}, text="rate limited"),
                _ok_response(),
            ]
        )
        s = _settings(tmp)
        s.llm_cache_enabled = False
        client = GroqClient(s)
        resp = client.complete("llama-3.1-8b-instant", [Msg(Role.USER, "hi")])
        assert resp.text == "hello from groq"
        assert route.call_count == 2
        client.close()


def test_fake_llm_satisfies_interface():
    from src.llm.interface import LLM

    fake = FakeLLM(lambda model, msgs: "fixed")
    assert isinstance(fake, LLM)
    assert fake.complete("m", [Msg(Role.USER, "x")]).text == "fixed"
