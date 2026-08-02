"""Tests for FAISS persistence and retrieval ordering."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.ingest import Chunk
from src.vectorstore import FAISSVectorStore


class KeywordEmbedder:
    """Small deterministic embedder that keeps tests offline."""

    @staticmethod
    def _vector(text: str) -> list[float]:
        lowered = text.lower()
        return [
            float("shipping" in lowered or "delivery" in lowered),
            float("refund" in lowered or "return" in lowered),
            float("crash" in lowered or "app" in lowered),
        ]

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Embed a batch into three keyword dimensions."""
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Embed one query."""
        return self.embed_texts([query])


def _chunks() -> list[Chunk]:
    return [
        Chunk("ship::chunk-000", "ship", "Shipping delivery was late.", "shipping", "2026-01-01"),
        Chunk("refund::chunk-000", "refund", "The refund was prompt.", "refunds", "2026-01-02"),
        Chunk("app::chunk-000", "app", "The mobile app will crash.", "mobile_app", "2026-01-03"),
    ]


def test_index_persists_and_reloads(tmp_path: Path) -> None:
    """A loaded index should return the same top semantic match."""
    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.json"
    store = FAISSVectorStore(KeywordEmbedder())
    store.build(_chunks())
    assert store.search("Where is my delivery?", 1)[0].chunk.document_id == "ship"
    store.save(index_path, metadata_path)

    reloaded = FAISSVectorStore(KeywordEmbedder())
    reloaded.load(index_path, metadata_path)
    result = reloaded.search("The application will crash", 1)[0]
    assert result.chunk.document_id == "app"
    assert result.score > 0.9
