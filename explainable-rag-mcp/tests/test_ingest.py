"""Tests for fault-tolerant feedback ingestion and chunking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingest import FeedbackDocument, chunk_documents, load_feedback


def test_empty_and_malformed_files_return_no_documents(tmp_path: Path) -> None:
    """Empty and malformed JSON inputs should never crash ingestion."""
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    malformed = tmp_path / "bad.json"
    malformed.write_text("{not valid", encoding="utf-8")
    assert load_feedback(empty) == []
    assert load_feedback(malformed) == []


def test_missing_fields_are_skipped_while_valid_records_continue(tmp_path: Path) -> None:
    """A bad record must not prevent a later valid record from loading."""
    path = tmp_path / "feedback.json"
    path.write_text(
        json.dumps(
            [
                {"id": "bad", "text": "Missing category", "date": "2026-01-01"},
                {
                    "id": "good",
                    "text": "First sentence. Second sentence. Third sentence.",
                    "category": "support",
                    "date": "2026-01-02",
                },
            ]
        ),
        encoding="utf-8",
    )
    assert [document.id for document in load_feedback(path)] == ["good"]


def test_sentence_chunking_has_configurable_overlap() -> None:
    """The final sentence of one chunk should overlap the next when configured."""
    document = FeedbackDocument(
        id="fb",
        text="One sentence. Two sentence. Three sentence. Four sentence.",
        category="test",
        date="2026-01-01",
    )
    chunks = chunk_documents([document], sentences_per_chunk=3, overlap_sentences=1)
    assert len(chunks) == 2
    assert "Three sentence." in chunks[0].text
    assert chunks[1].text.startswith("Three sentence.")


def test_invalid_overlap_is_rejected() -> None:
    """Overlap equal to chunk size would never advance and must be rejected."""
    with pytest.raises(ValueError):
        chunk_documents([], sentences_per_chunk=2, overlap_sentences=2)
