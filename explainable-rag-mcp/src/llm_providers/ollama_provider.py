"""Local Ollama REST implementation of the LLM provider interface."""

from __future__ import annotations

from typing import Any

import requests

from .base import LLMProvider


class OllamaProvider(LLMProvider):
    """Generate answers through a locally running Ollama server."""

    def __init__(
        self,
        model: str = "phi4-mini",
        url: str = "http://localhost:11434/api/generate",
        timeout: float = 60.0,
        session: Any | None = None,
    ) -> None:
        self.model = model
        self.url = url
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def provider_name(self) -> str:
        """Return the provider and active model."""
        return f"ollama/{self.model}"

    def generate(self, prompt: str) -> str:
        """Call Ollama and return an actionable message when it is unavailable."""
        try:
            response = self.session.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()
            return answer or "Ollama returned an empty response."
        except requests.ConnectionError:
            return (
                "Ollama is not running or cannot be reached. Run 'ollama serve', "
                "then ensure 'ollama pull phi4-mini' has completed."
            )
        except requests.Timeout:
            return "Ollama request timed out. Confirm the model is loaded and retry."
        except (requests.RequestException, ValueError) as exc:
            return f"Ollama request failed: {type(exc).__name__}."
