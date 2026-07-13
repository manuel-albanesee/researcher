"""
Unit tests for researcher.llm — the BYOK provider abstraction.

No real network calls: client *construction* against the openai/anthropic
SDKs is safe offline (it doesn't connect), and `.chat()` is tested by
swapping in a fake client after construction.
"""
from __future__ import annotations

import pytest

from researcher import llm as llm_module
from researcher.llm import LLMClient, LLMStats, ModelSpec


def test_model_spec_parses_provider_and_model():
    spec = ModelSpec.parse("openai://gpt-4o")
    assert spec.provider == "openai"
    assert spec.model == "gpt-4o"


def test_model_spec_rejects_missing_scheme():
    with pytest.raises(ValueError):
        ModelSpec.parse("gpt-4o")


def test_model_spec_rejects_unknown_provider():
    with pytest.raises(ValueError):
        ModelSpec.parse("madeup://model")


def test_model_spec_str_roundtrip():
    assert str(ModelSpec.parse("github://gpt-4o")) == "github://gpt-4o"


def test_llm_client_builds_openai_compatible_without_network():
    client = LLMClient("github://gpt-4o", api_key="fake-key")
    assert client.spec.provider == "github"


def test_llm_client_builds_ollama_without_key():
    client = LLMClient("ollama://llama3", api_key="")
    assert client.spec.model == "llama3"


def test_llm_client_builds_anthropic_without_network():
    client = LLMClient("anthropic://claude-sonnet-5", api_key="fake-key")
    assert client.spec.provider == "anthropic"


class _FakeUsage:
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content, prompt_tokens=10, completion_tokens=5):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage(prompt_tokens, completion_tokens)


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)

    def create(self, **kwargs):
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeChat:
    def __init__(self, responses):
        self.completions = _FakeCompletions(responses)


class _FakeOpenAIClient:
    def __init__(self, responses):
        self.chat = _FakeChat(responses)


def test_chat_tracks_stats_and_returns_content():
    stats = LLMStats()
    stats.start_run()
    client = LLMClient("github://gpt-4o", api_key="fake-key", stats=stats)
    client._client = _FakeOpenAIClient([_FakeResponse("hello world")])

    result = client.chat(system="sys", user="usr", max_tokens=100)

    assert result == "hello world"
    assert stats.calls == 1
    assert stats.prompt_tokens == 10
    assert stats.completion_tokens == 5


def test_chat_falls_back_on_rate_limit():
    client = LLMClient(
        "github://gpt-4o", api_key="fake-key", fallback_spec="github://gpt-4o-mini",
    )
    client._client = _FakeOpenAIClient([Exception("429 Too Many Requests")])
    client._fallback_client = _FakeOpenAIClient([_FakeResponse("fallback worked")])

    result = client.chat(system="sys", user="usr", max_tokens=100)
    assert result == "fallback worked"


def test_chat_reraises_non_rate_limit_errors():
    client = LLMClient("github://gpt-4o", api_key="fake-key")
    client._client = _FakeOpenAIClient([Exception("500 Internal Server Error")])

    with pytest.raises(Exception, match="500"):
        client.chat(system="sys", user="usr", max_tokens=100)


def test_check_api_key_reports_failure_cleanly(monkeypatch):
    def _boom(self, **kwargs):
        raise RuntimeError("auth failed")

    monkeypatch.setattr(LLMClient, "chat", _boom)
    result = llm_module.test_key("github://gpt-4o", "bad-key")
    assert result["ok"] is False
    assert "auth failed" in result["error"]
