"""Embedding indexing and rebuilds (A4).

Chunks are embedded as passages with the heading path prepended.  The vector
store and ``chunks.embed_model`` are kept in sync; a rebuild detects stale or
missing vectors and re-embeds only what is needed (or everything on a model
change / explicit full rebuild).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence

from app.core.config import settings
from app.core.db import connect
from app.core.jobs import update_progress
from app.services.chunk import build_embedding_text
from app.services.embeddings import Embedder, get_embedder
from app.services.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float], None]


def _batches(items: Sequence, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _select_chunks(
    conn, *, document_id: int | None = None, chunk_ids: Sequence[int] | None = None
):
    if chunk_ids is not None:
        ids = [int(chunk_id) for chunk_id in chunk_ids]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        return conn.execute(
            "SELECT id, document_id, text, heading_path, embed_model FROM chunks "
            f"WHERE id IN ({placeholders}) ORDER BY id",
            ids,
        ).fetchall()
    if document_id is not None:
        return conn.execute(
            "SELECT id, document_id, text, heading_path, embed_model FROM chunks "
            "WHERE document_id = ? ORDER BY id",
            (int(document_id),),
        ).fetchall()
    return conn.execute(
        "SELECT id, document_id, text, heading_path, embed_model FROM chunks ORDER BY id"
    ).fetchall()


def _index_rows(
    conn,
    rows,
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    progress_cb: ProgressCallback | None = None,
    base: float = 0.0,
    span: float = 100.0,
) -> int:
    if not rows:
        return 0
    vector_store.delete([str(row["id"]) for row in rows])
    batch_size = max(1, getattr(embedder, "batch_size", settings.embedding_batch_size))
    upsert_batch_size = 64
    embedded = 0
    total = len(rows)
    for batch in _batches(list(rows), batch_size):
        texts = [
            build_embedding_text(row["text"], row["heading_path"]) for row in batch
        ]
        vectors = embedder.embed(texts, kind="passage")
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"embedding model returned {len(vectors)} vectors for {len(batch)} texts"
            )
        for start in range(0, len(batch), upsert_batch_size):
            chunk = batch[start : start + upsert_batch_size]
            vector_chunk = vectors[start : start + upsert_batch_size]
            vector_store.upsert(
                [str(row["id"]) for row in chunk],
                vector_chunk,
                [
                    {
                        "document_id": int(row["document_id"]),
                        "embed_model": embedder.model_name,
                    }
                    for row in chunk
                ],
            )
        embedded += len(batch)
        if progress_cb is not None:
            progress_cb(base + span * embedded / total)
    ids = [str(row["id"]) for row in rows]
    placeholders = ",".join("?" for _ in ids)
    conn.execute(
        f"UPDATE chunks SET embed_model = ? WHERE id IN ({placeholders})",
        [embedder.model_name, *ids],
    )
    conn.commit()
    return embedded


def index_document(
    conn,
    document_id: int,
    *,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    progress_cb: ProgressCallback | None = None,
) -> int:
    """Delete and rebuild all vectors for one document. Returns embedded chunks."""
    embedder = embedder or get_embedder()
    vector_store = vector_store or get_vector_store()
    vector_store.delete_document(int(document_id))
    rows = _select_chunks(conn, document_id=document_id)
    return _index_rows(
        conn,
        rows,
        embedder=embedder,
        vector_store=vector_store,
        progress_cb=progress_cb,
    )


def index_chunk_ids(
    conn,
    chunk_ids: Sequence[int],
    *,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
) -> int:
    """Re-embed specific chunks (used after manual corrections)."""
    embedder = embedder or get_embedder()
    vector_store = vector_store or get_vector_store()
    rows = _select_chunks(conn, chunk_ids=chunk_ids)
    return _index_rows(
        conn,
        rows,
        embedder=embedder,
        vector_store=vector_store,
    )


def rebuild_indexes(
    *,
    full: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """Re-embed stale chunks, or everything when full / vectors are inconsistent."""
    conn = connect()
    try:
        total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if total == 0:
            if progress_cb is not None:
                progress_cb(100.0)
            return {"embedded": 0, "total": 0, "mode": "empty", "model": None}

        embedder = get_embedder()
        vector_store = get_vector_store()
        model = embedder.model_name
        rows = _select_chunks(conn)
        current_ids = {row["id"] for row in rows if row["embed_model"] == model}
        stale_rows = [row for row in rows if row["embed_model"] != model]
        if full or {int(chunk_id) for chunk_id in vector_store.ids()} != current_ids:
            if progress_cb is not None:
                progress_cb(2.0)
            vector_store.delete_all()
            targets = rows
            mode = "full"
        else:
            targets = stale_rows
            mode = "incremental" if stale_rows else "none"

        embedded = _index_rows(
            conn,
            targets,
            embedder=embedder,
            vector_store=vector_store,
            progress_cb=progress_cb,
            base=2.0,
            span=96.0,
        )
        return {"embedded": embedded, "total": total, "mode": mode, "model": model}
    finally:
        conn.close()


def delete_document_vectors(
    document_id: int, *, vector_store: VectorStore | None = None
) -> None:
    (vector_store or get_vector_store()).delete_document(int(document_id))


async def handle_embedding_rebuild(payload: dict) -> dict:
    job_id = payload.get("job_id")
    full = bool(payload.get("full"))

    def progress(percent: float) -> None:
        if job_id is not None:
            conn = connect()
            try:
                update_progress(conn, job_id, percent)
            finally:
                conn.close()

    return await asyncio.to_thread(
        rebuild_indexes, full=full, progress_cb=progress
    )