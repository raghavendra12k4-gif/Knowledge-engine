"""Local embedding provider (A4).

The embedding model and the query/passage prefixes are model-specific.  BGE
models use an instruction for queries (and no prefix for passages), while E5
models expect ``query:`` / ``passage:`` prefixes.  Keeping this in one place
prevents silent quality loss when the model is changed in Settings.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from app.core.config import settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str

    def embed(
        self, texts: Sequence[str], *, kind: str = "passage"
    ) -> list[list[float]]:
        """Embed texts as a query or a passage and return normalized vectors."""


def prefixes_for_model(model_name: str) -> tuple[str, str]:
    """Return (query_prefix, passage_prefix) for a model name."""
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    if "bge" in name and "m3" not in name:
        # BGE v1.5 instruction for queries; passages are used as-is.
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.device = device or settings.embedding_device
        self.batch_size = batch_size or settings.embedding_batch_size
        self._query_prefix, self._passage_prefix = prefixes_for_model(self.model_name)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - dependency check
                raise RuntimeError(
                    "sentence-transformers is not installed; add it to the environment"
                ) from exc
            logger.info(
                "Loading embedding model %s (device=%s)",
                self.model_name,
                self.device or "auto",
            )
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(
        self, texts: Sequence[str], *, kind: str = "passage"
    ) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        if kind not in {"query", "passage"}:
            raise ValueError(f"unknown embedding kind: {kind}")
        prefix = self._query_prefix if kind == "query" else self._passage_prefix
        model = self.model
        vectors: list[list[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = [prefix + text for text in items[start : start + self.batch_size]]
            encoded = model.encode(
                batch,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors.extend(vector.tolist() for vector in encoded)
        return vectors


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return SentenceTransformerEmbedder()