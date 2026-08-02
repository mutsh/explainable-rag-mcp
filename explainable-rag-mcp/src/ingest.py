"""Fault-tolerant feedback loading and sentence-based chunking."""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


LOGGER = logging.getLogger(__name__)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class FeedbackDocument:
    """A validated customer feedback document."""

    id: str
    text: str
    category: str
    date: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """An indivisible text chunk stored in the vector index."""

    chunk_id: str
    document_id: str
    text: str
    category: str
    date: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""
        return asdict(self)


def load_feedback(path: Path | str) -> list[FeedbackDocument]:
    """Load valid feedback entries, skipping malformed or incomplete records."""
    source = Path(path)
    try:
        raw_text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        LOGGER.warning("Could not read feedback file %s: %s", source, exc)
        return []
    if not raw_text.strip():
        LOGGER.warning("Feedback file %s is empty.", source)
        return []
    try:
        payload: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        LOGGER.warning("Malformed JSON in %s: %s", source, exc)
        return []

    records = payload.get("feedback", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        LOGGER.warning("Feedback JSON in %s must contain a list.", source)
        return []

    documents: list[FeedbackDocument] = []
    required = ("id", "text", "category", "date")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            LOGGER.warning("Skipping record %d: expected an object.", index)
            continue
        missing = [
            field
            for field in required
            if not isinstance(record.get(field), str) or not record[field].strip()
        ]
        if missing:
            LOGGER.warning(
                "Skipping record %d: missing/invalid fields %s.", index, ", ".join(missing)
            )
            continue
        documents.append(
            FeedbackDocument(**{field: record[field].strip() for field in required})
        )
    return documents


def split_sentences(text: str) -> list[str]:
    """Split text at sentence-ending punctuation without external tokenizers."""
    return [sentence.strip() for sentence in SENTENCE_BOUNDARY.split(text) if sentence.strip()]


def chunk_documents(
    documents: Iterable[FeedbackDocument],
    sentences_per_chunk: int = 3,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Chunk documents by sentence count with a configurable sentence overlap."""
    if sentences_per_chunk < 1:
        raise ValueError("sentences_per_chunk must be at least 1")
    if overlap_sentences < 0 or overlap_sentences >= sentences_per_chunk:
        raise ValueError("overlap_sentences must be between 0 and chunk size - 1")

    chunks: list[Chunk] = []
    step = sentences_per_chunk - overlap_sentences
    for document in documents:
        sentences = split_sentences(document.text)
        if not sentences:
            continue
        for chunk_number, start in enumerate(range(0, len(sentences), step)):
            selected = sentences[start : start + sentences_per_chunk]
            if not selected:
                break
            chunks.append(
                Chunk(
                    chunk_id=f"{document.id}::chunk-{chunk_number:03d}",
                    document_id=document.id,
                    text=" ".join(selected),
                    category=document.category,
                    date=document.date,
                )
            )
            if start + sentences_per_chunk >= len(sentences):
                break
    return chunks


def load_and_chunk(
    path: Path | str, sentences_per_chunk: int = 3, overlap_sentences: int = 1
) -> list[Chunk]:
    """Load feedback and return sentence chunks in one operation."""
    return chunk_documents(
        load_feedback(path), sentences_per_chunk, overlap_sentences
    )


def main() -> None:
    """Inspect ingestion output from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sentences", type=int, default=3)
    parser.add_argument("--overlap", type=int, default=1)
    args = parser.parse_args()
    chunks = load_and_chunk(args.path, args.sentences, args.overlap)
    print(json.dumps([chunk.to_dict() for chunk in chunks], indent=2))


if __name__ == "__main__":
    main()
