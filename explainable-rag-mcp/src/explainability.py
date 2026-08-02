"""Human-readable explanations for vector retrieval results."""

from __future__ import annotations

import re
from typing import Any, Iterable

from .vectorstore import SearchResult


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "and", "are", "but", "for", "from", "had", "has", "have", "how", "not",
    "our", "that", "the", "their", "this", "was", "were", "what", "when",
    "where", "which", "with", "you", "your",
}


def keywords(text: str) -> set[str]:
    """Extract normalized content words for explanation only."""
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def explain_result(query: str, result: SearchResult) -> dict[str, Any]:
    """Return score, matched keywords, and a plain-language retrieval reason."""
    matched = sorted(keywords(query) & keywords(result.chunk.text))
    if matched:
        reason = f"Matched on keywords: {', '.join(matched[:8])}."
    else:
        reason = (
            "Selected because its semantic meaning is close to the query, "
            "even though there are no exact content-word matches."
        )
    return {
        "chunk_id": result.chunk.chunk_id,
        "text": result.chunk.text,
        "score": round(result.score, 6),
        "matched_keywords": matched,
        "reason": reason,
    }


def explain_results(query: str, results: Iterable[SearchResult]) -> list[dict[str, Any]]:
    """Explain every retrieved result; raw scores are never returned alone."""
    return [explain_result(query, result) for result in results]
