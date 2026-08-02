"""Orchestration layer for retrieval, explanation, generation, and auditing."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from config import Settings

from .audit_log import AuditLog
from .embed import EmbeddingService
from .explainability import explain_results
from .ingest import load_and_chunk
from .llm_providers import create_provider
from .llm_providers.base import LLMProvider
from .vectorstore import FAISSVectorStore


LOGGER = logging.getLogger(__name__)


class RAGAgent:
    """Provider-neutral explainable RAG pipeline used by MCP and evaluation code."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        provider: LLMProvider | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or EmbeddingService(
            settings.embedding_model, settings.cache_dir
        )
        self.vector_store = vector_store or FAISSVectorStore(self.embedder)
        self.provider = provider or create_provider(settings)
        self.audit_log = audit_log or AuditLog(settings.audit_path)
        self._ready = self.vector_store.index is not None
        self._initialization_lock = threading.Lock()

    def _build_index(self) -> None:
        chunks = load_and_chunk(
            self.settings.data_path,
            self.settings.chunk_sentences,
            self.settings.chunk_overlap,
        )
        if not chunks:
            raise RuntimeError(
                f"No valid feedback chunks were loaded from {self.settings.data_path}."
            )
        self.vector_store.build(chunks)
        self.vector_store.save(self.settings.index_path, self.settings.metadata_path)

    def ensure_ready(self, force_rebuild: bool = False) -> None:
        """Load the persistent index, rebuilding only when missing or requested."""
        if self._ready and not force_rebuild:
            return
        with self._initialization_lock:
            if self._ready and not force_rebuild:
                return
            if (
                not force_rebuild
                and Path(self.settings.index_path).exists()
                and Path(self.settings.metadata_path).exists()
            ):
                try:
                    self.vector_store.load(
                        self.settings.index_path, self.settings.metadata_path
                    )
                except (OSError, ValueError, KeyError) as exc:
                    LOGGER.warning("Persistent index is invalid; rebuilding: %s", exc)
                    self._build_index()
            else:
                self._build_index()
            self._ready = True

    @staticmethod
    def _prompt(query: str, sources: list[dict[str, Any]]) -> str:
        context = "\n\n".join(
            f"[{source['chunk_id']}] {source['text']}" for source in sources
        )
        return (
            "Use only the customer-feedback excerpts below to answer the question. "
            "Synthesize recurring themes, preserve uncertainty, and cite chunk IDs in "
            "square brackets. If the excerpts are insufficient, say so.\n\n"
            f"Feedback context:\n{context}\n\nQuestion: {query}"
        )

    def retrieve_and_explain(self, query: str, k: int | None = None) -> dict[str, Any]:
        """Execute RAG and return answer, explained sources, audit ID, and provider."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        requested_k = self.settings.top_k if k is None else k
        if requested_k < 1 or requested_k > 20:
            raise ValueError("k must be between 1 and 20")

        self.ensure_ready()
        results = self.vector_store.search(normalized_query, requested_k)
        sources = explain_results(normalized_query, results)
        answer = self.provider.generate(self._prompt(normalized_query, sources))
        audit_entry = self.audit_log.append(
            normalized_query,
            [source["chunk_id"] for source in sources],
            answer,
        )
        return {
            "answer": answer,
            "sources": sources,
            "audit_id": audit_entry["audit_id"],
            "llm_provider_used": self.provider.provider_name,
        }
