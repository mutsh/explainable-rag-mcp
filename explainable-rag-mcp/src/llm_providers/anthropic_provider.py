"""Anthropic Messages API implementation of the LLM provider interface."""

from __future__ import annotations

from typing import Any

import anthropic

from .base import LLMProvider


class AnthropicProvider(LLMProvider):
    """Generate answers with Claude Sonnet 5 or the lightweight Haiku fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-5",
        fallback_model: str = "claude-haiku-4-5-20251001",
        use_fallback: bool = False,
        max_tokens: int = 700,
        timeout: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.model = fallback_model if use_fallback else model
        self.max_tokens = max_tokens
        self._missing_key = not api_key and client is None
        self.client = client or (
            anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=2)
            if api_key
            else None
        )

    @property
    def provider_name(self) -> str:
        """Return the provider and active model."""
        return f"anthropic/{self.model}"

    def generate(self, prompt: str) -> str:
        """Call Anthropic and translate operational failures into clear messages."""
        if self._missing_key or self.client is None:
            return "Anthropic unavailable: set ANTHROPIC_API_KEY before using this provider."
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=(
                    "Answer only from the supplied customer-feedback context. "
                    "State when the context is insufficient and do not invent facts."
                ),
                messages=[{"role": "user", "content": prompt}],
            )
            text_blocks = [
                block.text
                for block in message.content
                if getattr(block, "type", None) == "text" and getattr(block, "text", None)
            ]
            return "\n".join(text_blocks) or "Anthropic returned an empty response."
        except anthropic.RateLimitError:
            return "Anthropic rate limit reached. Wait briefly and retry the request."
        except anthropic.APITimeoutError:
            return "Anthropic request timed out. Check connectivity and retry."
        except anthropic.APIConnectionError:
            return "Anthropic network error: the API could not be reached."
        except anthropic.APIStatusError as exc:
            return f"Anthropic API error ({exc.status_code}): request could not be completed."
        except Exception as exc:  # Defensive boundary: an MCP tool should not crash the server.
            return f"Anthropic provider error: {type(exc).__name__}."
