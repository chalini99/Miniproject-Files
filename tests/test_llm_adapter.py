import json
from unittest.mock import patch
from urllib.error import URLError

import pytest

from src.agents.llm_adapter import (
    LLMAdapter,
    LLMConnectionError,
    LLMMalformedResponseError,
    LLMTimeoutError,
)


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_ollama_adapter_parses_chat_response(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "llama3.2:1b")
    adapter = LLMAdapter()

    payload = {"message": {"role": "assistant", "content": "  Synthesized answer [doc_00001].  "}}
    with patch("src.agents.llm_adapter.urlopen", return_value=_FakeResponse(payload)):
        answer = adapter("Use source [doc_00001]")

    assert answer == "Synthesized answer [doc_00001]."


def test_ollama_adapter_rejects_empty_response(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    adapter = LLMAdapter()

    with (
        patch(
            "src.agents.llm_adapter.urlopen",
            return_value=_FakeResponse({"message": {"content": ""}}),
        ),
        pytest.raises(RuntimeError, match="empty answer"),
    ):
        adapter("Question")


def test_ollama_adapter_classifies_connection_failure(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    adapter = LLMAdapter()

    with (
        patch("src.agents.llm_adapter.urlopen", side_effect=URLError("down")),
        pytest.raises(LLMConnectionError, match="unavailable"),
    ):
        adapter("Question")


def test_ollama_adapter_classifies_timeout(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    adapter = LLMAdapter()

    with (
        patch("src.agents.llm_adapter.urlopen", side_effect=TimeoutError()),
        pytest.raises(LLMTimeoutError, match="timed out"),
    ):
        adapter("Question")


def test_ollama_adapter_classifies_malformed_json(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    adapter = LLMAdapter()

    class _InvalidResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b"{invalid"

    with (
        patch("src.agents.llm_adapter.urlopen", return_value=_InvalidResponse()),
        pytest.raises(LLMMalformedResponseError, match="invalid response"),
    ):
        adapter("Question")
