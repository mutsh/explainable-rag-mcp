"""Provider factory for interchangeable cloud and local LLM clients."""

from __future__ import annotations

from config import Settings

from .anthropic_provider import AnthropicProvider
from .base import LLMProvider
from .ollama_provider import OllamaProvider


def create_provider(settings: Settings) -> LLMProvider:
    """Instantiate the provider selected by validated runtime settings."""
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            fallback_model=settings.anthropic_fallback_model,
            use_fallback=settings.anthropic_use_fallback,
            max_tokens=settings.max_output_tokens,
            timeout=settings.request_timeout_seconds,
        )
    return OllamaProvider(
        model=settings.ollama_model,
        url=settings.ollama_url,
        timeout=settings.request_timeout_seconds,
    )


__all__ = ["AnthropicProvider", "LLMProvider", "OllamaProvider", "create_provider"]
