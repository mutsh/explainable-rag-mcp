"""End-to-end orchestration test with deterministic in-memory doubles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import Settings
from src.audit_log import AuditLog
from src.ingest import Chunk
from src.llm_providers.base import LLMProvider
from src.rag_agent import RAGAgent
from src.vectorstore import SearchResult


class FakeStore:
    """Ready vector store returning one deterministic source."""

    index = object()

    def search(self, query: str, k: int) -> list[SearchResult]:
        assert query and k == 1
        return [
            SearchResult(
                Chunk(
                    "fb-test::chunk-000",
                    "fb-test",
                    "The refund was delayed for three weeks.",
                    "refunds",
                    "2026-01-01",
                ),
                0.91,
            )
        ]


class FakeProvider(LLMProvider):
    """Provider double that proves provider neutrality."""

    @property
    def provider_name(self) -> str:
        return "fake/test"

    def generate(self, prompt: str) -> str:
        assert "fb-test::chunk-000" in prompt
        return "Refunds were delayed [fb-test::chunk-000]."


def test_agent_returns_explanation_and_audit_id(tmp_path: Path) -> None:
    """One call should retrieve, explain, generate, and append a valid audit entry."""
    audit = AuditLog(tmp_path / "audit.jsonl")
    agent = RAGAgent(
        Settings(audit_path=tmp_path / "audit.jsonl"),
        vector_store=FakeStore(),  # type: ignore[arg-type]
        provider=FakeProvider(),
        audit_log=audit,
    )
    result: dict[str, Any] = agent.retrieve_and_explain("Why was my refund delayed?", 1)
    assert result["llm_provider_used"] == "fake/test"
    assert result["sources"][0]["matched_keywords"] == ["delayed", "refund"]
    assert result["sources"][0]["reason"].startswith("Matched on keywords")
    assert result["audit_id"]
    assert audit.verify_chain() == (True, None)
