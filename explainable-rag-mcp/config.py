"""Central runtime configuration for the explainable RAG MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_feedback.json"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "embeddings"
DEFAULT_INDEX_PATH = PROJECT_ROOT / ".cache" / "feedback.faiss"
DEFAULT_METADATA_PATH = PROJECT_ROOT / ".cache" / "feedback.metadata.json"
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "audit_log.jsonl"

ProviderName = Literal["anthropic", "ollama"]


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated application settings loaded from environment variables."""

    llm_provider: ProviderName = "anthropic"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"
    anthropic_fallback_model: str = "claude-haiku-4-5-20251001"
    anthropic_use_fallback: bool = False
    ollama_model: str = "phi4-mini"
    ollama_url: str = "http://localhost:11434/api/generate"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 3
    chunk_sentences: int = 3
    chunk_overlap: int = 1
    request_timeout_seconds: float = 60.0
    max_output_tokens: int = 700
    data_path: Path = DEFAULT_DATA_PATH
    cache_dir: Path = DEFAULT_CACHE_DIR
    index_path: Path = DEFAULT_INDEX_PATH
    metadata_path: Path = DEFAULT_METADATA_PATH
    audit_path: Path = DEFAULT_AUDIT_PATH

    @classmethod
    def from_env(cls, provider_override: str | None = None) -> "Settings":
        """Create settings, applying an optional CLI provider override."""
        raw_provider = (provider_override or os.getenv("LLM_PROVIDER", "anthropic")).lower()
        if raw_provider not in {"anthropic", "ollama"}:
            raise ValueError("LLM_PROVIDER must be either 'anthropic' or 'ollama'.")

        def env_bool(name: str, default: bool = False) -> bool:
            """Parse a conventional boolean environment variable."""
            return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}

        return cls(
            llm_provider=cast(ProviderName, raw_provider),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5"),
            anthropic_fallback_model=os.getenv(
                "ANTHROPIC_FALLBACK_MODEL", "claude-haiku-4-5-20251001"
            ),
            anthropic_use_fallback=env_bool("ANTHROPIC_USE_FALLBACK"),
            ollama_model=os.getenv("OLLAMA_MODEL", "phi4-mini"),
            ollama_url=os.getenv(
                "OLLAMA_URL", "http://localhost:11434/api/generate"
            ),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            top_k=int(os.getenv("TOP_K", "3")),
            chunk_sentences=int(os.getenv("CHUNK_SENTENCES", "3")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "1")),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
            max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "700")),
            data_path=Path(os.getenv("DATA_PATH", str(DEFAULT_DATA_PATH))),
            cache_dir=Path(os.getenv("EMBEDDING_CACHE_DIR", str(DEFAULT_CACHE_DIR))),
            index_path=Path(os.getenv("FAISS_INDEX_PATH", str(DEFAULT_INDEX_PATH))),
            metadata_path=Path(
                os.getenv("FAISS_METADATA_PATH", str(DEFAULT_METADATA_PATH))
            ),
            audit_path=Path(os.getenv("AUDIT_LOG_PATH", str(DEFAULT_AUDIT_PATH))),
        )
