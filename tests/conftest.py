import hashlib
import re

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import create_app


class FakeEmbedder:
    """Deterministic token-hash embeddings for tests (no model download)."""

    model_name = settings.embedding_model_name
    batch_size = 32

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts, *, kind: str = "passage") -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest, "big") % self.dim
                vector[index] += 1.0
            norm = sum(value * value for value in vector) ** 0.5
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


@pytest.fixture(autouse=True)
def fake_embedding_stack(monkeypatch):
    from app.services import indexing
    from app.services.vector_store import MemoryVectorStore

    embedder = FakeEmbedder()
    store = MemoryVectorStore()
    monkeypatch.setattr(indexing, "get_embedder", lambda: embedder)
    monkeypatch.setattr(indexing, "get_vector_store", lambda: store)
    from app.services import search as search_service

    monkeypatch.setattr(search_service, "get_embedder", lambda: embedder)
    monkeypatch.setattr(search_service, "get_vector_store", lambda: store)
    return embedder, store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with TestClient(create_app()) as c:  # context manager runs startup (migrations)
        yield c
