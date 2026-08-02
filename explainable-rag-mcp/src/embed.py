"""Sentence-transformer embeddings with content-addressed local caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray


FloatMatrix = NDArray[np.float32]


class EmbeddingService:
    """Generate normalized embeddings and cache each unique text on disk."""

    def __init__(self, model_name: str, cache_dir: Path | str) -> None:
        self.model_name = model_name
        model_slug = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:12]
        self.cache_dir = Path(cache_dir) / model_slug
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _cache_path(self, text: str) -> Path:
        return self.cache_dir / f"{self._text_key(text)}.npy"

    def _write_vector(self, path: Path, vector: FloatMatrix) -> None:
        temp_path = path.with_suffix(".tmp")
        with temp_path.open("wb") as handle:
            np.save(handle, vector, allow_pickle=False)
        temp_path.replace(path)

    def embed_texts(self, texts: Sequence[str]) -> FloatMatrix:
        """Return one L2-normalized float32 embedding per input string."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[FloatMatrix | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for index, text in enumerate(texts):
            path = self._cache_path(text)
            try:
                vectors[index] = np.asarray(
                    np.load(path, allow_pickle=False), dtype=np.float32
                )
            except (OSError, ValueError):
                missing_indices.append(index)
                missing_texts.append(text)

        if missing_texts:
            generated = np.asarray(
                self._get_model().encode(
                    missing_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            for position, vector in zip(missing_indices, generated, strict=True):
                vectors[position] = vector
                self._write_vector(self._cache_path(texts[position]), vector)

        return np.vstack([vector for vector in vectors if vector is not None]).astype(
            np.float32, copy=False
        )

    def embed_query(self, query: str) -> FloatMatrix:
        """Embed one retrieval query as a two-dimensional matrix."""
        return self.embed_texts([query])
