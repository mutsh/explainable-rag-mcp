"""Persistent FAISS vector store for feedback chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import faiss
import numpy as np
from numpy.typing import NDArray

from .ingest import Chunk


class Embedder(Protocol):
    """Structural interface required by the vector store."""

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Embed a batch of document texts."""
        ...

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Embed one search query."""
        ...


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A retrieved chunk and its cosine similarity score."""

    chunk: Chunk
    score: float


class FAISSVectorStore:
    """Build, save, load, and query an inner-product FAISS index."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.index: Any | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: Sequence[Chunk]) -> None:
        """Build a normalized inner-product index from chunks."""
        if not chunks:
            raise ValueError("Cannot build a vector store without chunks.")
        embeddings = np.asarray(
            self.embedder.embed_texts([chunk.text for chunk in chunks]), dtype=np.float32
        )
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding service returned an unexpected matrix shape.")
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks = list(chunks)

    def save(self, index_path: Path | str, metadata_path: Path | str) -> None:
        """Persist the FAISS index and ordered chunk metadata."""
        if self.index is None:
            raise RuntimeError("Build or load the vector store before saving.")
        index_target = Path(index_path)
        metadata_target = Path(metadata_path)
        index_target.parent.mkdir(parents=True, exist_ok=True)
        metadata_target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_target))
        payload = {
            "format_version": 1,
            "dimension": int(self.index.d),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        temp_path = metadata_target.with_suffix(metadata_target.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(metadata_target)

    def load(self, index_path: Path | str, metadata_path: Path | str) -> None:
        """Load a previously persisted index and verify metadata alignment."""
        index = faiss.read_index(str(Path(index_path)))
        payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in payload["chunks"]]
        if index.ntotal != len(chunks):
            raise ValueError("FAISS index and metadata contain different record counts.")
        if int(payload["dimension"]) != index.d:
            raise ValueError("FAISS index and metadata dimensions do not match.")
        self.index = index
        self.chunks = chunks

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return the top-k chunks ordered by cosine similarity."""
        if self.index is None:
            raise RuntimeError("Vector store has not been built or loaded.")
        if k < 1:
            raise ValueError("k must be at least 1")
        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("Query embedding must have shape (1, dimension).")
        faiss.normalize_L2(query_vector)
        scores, indices = self.index.search(query_vector, min(k, len(self.chunks)))
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(score))
            for score, index in zip(scores[0], indices[0], strict=True)
            if index >= 0
        ]
