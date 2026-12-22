"""Vector store interface (A4).

Chroma is the default persistent implementation with cosine similarity.  The
interface is deliberately small so another local store can be dropped in
without touching indexing or search code.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from app.core.config import settings

logger = logging.getLogger(__name__)

Vector = list[float]


class VectorStore(Protocol):
    def upsert(
        self,
        ids: Sequence[str],
        vectors: Sequence[Vector],
        metadatas: Sequence[dict],
    ) -> None: ...

    def query(
        self, vector: Vector, *, k: int, where: dict | None = None
    ) -> list[tuple[str, float, dict]]:
        """Return (id, similarity, metadata), best first."""

    def delete(self, ids: Sequence[str]) -> None: ...

    def delete_document(self, document_id: int) -> None: ...

    def delete_all(self) -> None: ...

    def ids(self) -> list[str]: ...

    def count(self) -> int: ...


def _cosine(a: Vector, b: Vector) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _matches_where(where: dict, metadata: dict) -> bool:
    for key, expected in where.items():
        if key.startswith("$"):
            continue
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if "$eq" in expected and actual != expected["$eq"]:
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True


class MemoryVectorStore:
    """In-memory cosine store used by tests and as a reference implementation."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[Vector, dict]] = {}

    def upsert(
        self,
        ids: Sequence[str],
        vectors: Sequence[Vector],
        metadatas: Sequence[dict],
    ) -> None:
        if not (len(ids) == len(vectors) == len(metadatas)):
            raise ValueError("ids, vectors and metadatas must have equal length")
        for chunk_id, vector, metadata in zip(ids, vectors, metadatas):
            self._items[str(chunk_id)] = ([float(v) for v in vector], dict(metadata))

    def query(
        self, vector: Vector, *, k: int, where: dict | None = None
    ) -> list[tuple[str, float, dict]]:
        hits = [
            (chunk_id, _cosine(vector, item_vector), metadata)
            for chunk_id, (item_vector, metadata) in self._items.items()
            if not where or _matches_where(where, metadata)
        ]
        hits.sort(key=lambda hit: hit[1], reverse=True)
        return hits[:k]

    def delete(self, ids: Sequence[str]) -> None:
        for chunk_id in ids:
            self._items.pop(str(chunk_id), None)

    def delete_document(self, document_id: int) -> None:
        for chunk_id, (_, metadata) in list(self._items.items()):
            if metadata.get("document_id") == document_id:
                self._items.pop(chunk_id, None)

    def delete_all(self) -> None:
        self._items.clear()

    def ids(self) -> list[str]:
        return list(self._items)

    def count(self) -> int:
        return len(self._items)


class ChromaVectorStore:
    def __init__(self, path: Path | str, collection_name: str = "chunks") -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - dependency check
            raise RuntimeError(
                "chromadb is not installed; add it to the environment"
            ) from exc
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: Sequence[str],
        vectors: Sequence[Vector],
        metadatas: Sequence[dict],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=list(ids),
            embeddings=[list(vector) for vector in vectors],
            metadatas=list(metadatas),
        )

    def query(
        self, vector: Vector, *, k: int, where: dict | None = None
    ) -> list[tuple[str, float, dict]]:
        total = self._collection.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(vector)],
            n_results=min(k, total),
            where=where,
            include=["distances", "metadatas"],
        )
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = (result.get("metadatas") or [None])[0]
        if metadatas is None:
            metadatas = [{} for _ in ids]
        return [
            (str(chunk_id), 1.0 - float(distance), dict(metadata or {}))
            for chunk_id, distance, metadata in zip(ids, distances, metadatas)
        ]

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._collection.delete(ids=list(ids))

    def delete_document(self, document_id: int) -> None:
        self._collection.delete(where={"document_id": int(document_id)})

    def delete_all(self) -> None:
        while True:
            page = self._collection.get(limit=1000, include=[])
            ids = page.get("ids", [])
            if not ids:
                break
            self._collection.delete(ids=ids)

    def ids(self) -> list[str]:
        found: list[str] = []
        offset = 0
        while True:
            page = self._collection.get(limit=1000, offset=offset, include=[])
            ids = page.get("ids", [])
            if not ids:
                break
            found.extend(ids)
            offset += len(ids)
        return found

    def count(self) -> int:
        return int(self._collection.count())


def get_vector_store() -> VectorStore:
    path = settings.vector_dir
    path.mkdir(parents=True, exist_ok=True)
    return ChromaVectorStore(path, settings.vector_collection)