"""Contract and failure-behavior tests for both LLM providers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import requests

from src.llm_providers.anthropic_provider import AnthropicProvider
from src.llm_providers.base import LLMProvider
from src.llm_providers.ollama_provider import OllamaProvider


class FakeMessages:
    """Minimal Anthropic messages resource test double."""

    def create(self, **_: Any) -> Any:
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Grounded answer")])


class FailingSession:
    """Requests session that simulates an offline Ollama service."""

    def post(self, *_: Any, **__: Any) -> Any:
        raise requests.ConnectionError("offline")


def test_both_providers_share_the_abstract_interface() -> None:
    """The orchestrator can treat cloud and local providers identically."""
    anthropic = AnthropicProvider(
        api_key="test", client=SimpleNamespace(messages=FakeMessages())
    )
    ollama = OllamaProvider(session=FailingSession())
    assert isinstance(anthropic, LLMProvider)
    assert isinstance(ollama, LLMProvider)
    assert anthropic.generate("prompt") == "Grounded answer"


def test_ollama_connection_failure_is_actionable() -> None:
    """An offline daemon should return instructions instead of raising."""
    provider = OllamaProvider(session=FailingSession())
    message = provider.generate("prompt")
    assert "ollama serve" in message
    assert "phi4-mini" in message


def test_anthropic_without_key_fails_gracefully() -> None:
    """A missing key should be reported as data, not crash the MCP server."""
    message = AnthropicProvider(api_key="").generate("prompt")
    assert "ANTHROPIC_API_KEY" in message
