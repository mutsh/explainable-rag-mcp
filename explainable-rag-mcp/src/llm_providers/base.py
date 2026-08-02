"""Abstract interface shared by all LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Provider-neutral text generation contract."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the configured provider/model label."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text or return a clear provider error message."""
