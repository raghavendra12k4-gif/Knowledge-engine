"""Hybrid search (A4).

Retrieval: FTS5 BM25 top-50 and a semantic vector top-50, merged with
Reciprocal Rank Fusion (``1 / (60 + rank)``).  Results carry their rank
breakdown, FTS5 highlight markers and the matched query terms so the UI can
show *why* a chunk matched.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from app.services.embeddings import Embedder, get_embedder
from app.services.vector_store import VectorStore, get_vector_store

_CANDIDATES = 50
_RRF_K = 60
_HL_START = "\ue000"
_HL_END = "\ue001"
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "this",
    "that",
    "these",
    "those",
    "can",
    "may",
    "might",
    "do",
    "does",
    "did",
    # Question words / filler
    "what",
    "how",
    "why",
    "when",
    "where",
    "which",
    "who",
    "me",
    "my",
    "i",
    "you",
    "about",
    "explain",
    "tell",
    "please",
}


def _tokens(query: str) -> list[str]:
    return _TOKEN_RE.findall(query or "")


def _fts_match_query(query: str, *, mode: str = "hybrid") -> str | None:
    tokens = _tokens(query)
    if not tokens:
        return None
    meaningful = [t for t in tokens if t.lower() not in _STOPWORDS]
    if meaningful:
        quoted = ['"' + token.replace('"', '""') + '"' for token in meaningful]
        return " OR ".join(quoted)
    # Nothing left after stopword filtering.
    if mode == "keyword":
        # Fall back to all words.
        quoted = ['"' + token.replace('"', '""') + '"' for token in tokens]
        return " OR ".join(quoted)
    # Hybrid/semantic: let vector search handle it alone.
    return None


def _contains(text: str, token: str) -> bool:
    return (
        re.search(
            rf"\b{re.escape(token)}\b",
            text or "",
            flags=re.UNICODE | re.IGNORECASE,
        )
        is not None
    )


def _fetch_fts(
    conn: sqlite3.Connection,
    match: str,
    *,
    limit: int,
    kind: str | None,
    tag: str | None,
    date: str | None,
    document_id: int | None = None,
) -> list[sqlite3.Row]:
    filters: list[str] = []
    params: list[Any] = [_HL_START, _HL_END, match]
    if kind is not None:
        filters.append("d.kind = ?")
        params.append(kind)
    if tag is not None:
        filters.append(
            "EXISTS (SELECT 1 FROM json_each(d.tags) AS j WHERE j.value = ?)"
        )
        params.append(tag)
    if date is not None:
        filters.append("date(d.created_at) = ?")
        params.append(date)
    if document_id is not None:
        filters.append("d.id = ?")
        params.append(document_id)
    where = f"AND {' AND '.join(filters)}" if filters else ""
    params.append(limit)
    return conn.execute(
        f"""
        SELECT c.id, c.document_id, d.title, d.kind, d.status, d.created_at,
               c.text, c.heading_path, c.locator, c.token_count, c.flagged,
               c.text_source, c.confidence, c.embed_model,
               bm25(chunks_fts) AS bm25_score,
               highlight(chunks_fts, 4, ?, ?) AS highlight
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
        {where}
        ORDER BY bm25_score
        LIMIT ?
        """,
        params,
    ).fetchall()


def _load_documents(
    conn: sqlite3.Connection, document_ids: list[int]
) -> dict[int, sqlite3.Row]:
    if not document_ids:
        return {}
    placeholders = ",".join("?" for _ in document_ids)
    rows = conn.execute(
        f"SELECT id, title, kind, status, created_at, tags FROM documents "
        f"WHERE id IN ({placeholders})",
        document_ids,
    ).fetchall()
    return {int(row["id"]): row for row in rows}


def _load_chunks(
    conn: sqlite3.Connection, chunk_ids: list[int]
) -> dict[int, sqlite3.Row]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = conn.execute(
        f"SELECT c.id, c.document_id, c.text, c.heading_path, c.locator, "
        f"c.page_start, c.page_end, c.token_count, c.flagged, c.text_source, "
        f"c.kind, c.table_id, c.confidence, c.embed_model "
        f"FROM chunks c WHERE c.id IN ({placeholders})",
        chunk_ids,
    ).fetchall()
    return {int(row["id"]): row for row in rows}


def _matches_filters(
    doc: sqlite3.Row,
    *,
    kind: str | None,
    tag: str | None,
    date: str | None,
    document_id: int | None = None,
) -> bool:
    if document_id is not None and int(doc["id"]) != document_id:
        return False
    if kind is not None and doc["kind"] != kind:
        return False
    if date is not None and (doc["created_at"] or "")[:10] != date:
        return False
    if tag is not None:
        try:
            tags = json.loads(doc["tags"] or "[]")
        except (TypeError, json.JSONDecodeError):
            tags = []
        if tag not in tags:
            return False
    return True


def _base_result(
    chunk: sqlite3.Row,
    doc: sqlite3.Row,
    *,
    vector_rank: int | None,
    vector_score: float | None,
    bm25_rank: int | None,
    bm25_score: float | None,
    highlight: str | None,
    matched_terms: list[str],
) -> dict:
    sources = []
    if bm25_rank is not None:
        sources.append("fts")
    if vector_rank is not None:
        sources.append("vector")
    locator = chunk["locator"]
    if isinstance(locator, str):
        try:
            locator = json.loads(locator)
        except json.JSONDecodeError:
            pass
    return {
        "id": chunk["id"],
        "chunk_id": chunk["id"],
        "document_id": doc["id"],
        "title": doc["title"],
        "kind": doc["kind"],
        "status": doc["status"],
        "created_at": doc["created_at"],
        "text": chunk["text"],
        "chunk_kind": chunk["kind"] if "kind" in chunk.keys() else "paragraph",
        "table_id": chunk["table_id"] if "table_id" in chunk.keys() else None,
        "highlight": highlight,
        "heading_path": chunk["heading_path"],
        "locator": locator,
        "page_start": chunk["page_start"] if "page_start" in chunk.keys() else None,
        "page_end": chunk["page_end"] if "page_end" in chunk.keys() else None,
        "token_count": chunk["token_count"],
        "confidence": chunk["confidence"],
        "flagged": bool(chunk["flagged"]),
        "text_source": chunk["text_source"],
        "embed_model": chunk["embed_model"],
        "vector_rank": vector_rank,
        "vector_score": vector_score,
        "bm25_rank": bm25_rank,
        "bm25_score": bm25_score,
        "matched_terms": matched_terms,
        "sources": sources,
    }


def _matching_document_ids(
    conn: sqlite3.Connection,
    *,
    kind: str | None,
    tag: str | None,
    date: str | None,
    document_id: int | None = None,
) -> list[int] | None:
    """Return document IDs matching the filters, or None when no filter applies.

    Used to push document-level metadata filters into vector retrieval so the
    top-k is computed among matching documents rather than globally.
    """
    if kind is None and tag is None and date is None and document_id is None:
        return None
    sql = "SELECT id FROM documents WHERE 1=1"
    params: list[Any] = []
    if kind is not None:
        sql += " AND kind = ?"
        params.append(kind)
    if tag is not None:
        sql += " AND EXISTS (SELECT 1 FROM json_each(tags) AS j WHERE j.value = ?)"
        params.append(tag)
    if date is not None:
        sql += " AND date(created_at) = ?"
        params.append(date)
    if document_id is not None:
        sql += " AND id = ?"
        params.append(document_id)
    rows = conn.execute(sql, params).fetchall()
    return [int(row["id"]) for row in rows]


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    mode: str = "hybrid",
    limit: int = 10,
    kind: str | None = None,
    tag: str | None = None,
    date: str | None = None,
    document_id: int | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
) -> dict:
    query = (query or "").strip()
    limit = max(1, min(int(limit), 50))
    if mode not in {"hybrid", "keyword", "semantic"}:
        raise ValueError(f"unknown search mode: {mode}")
    if not query:
        return {"query": query, "mode": mode, "results": []}

    embedder = embedder or get_embedder()
    vector_store = vector_store or get_vector_store()

    fts_hits: dict[int, dict] = {}
    if mode in {"hybrid", "keyword"}:
        match = _fts_match_query(query, mode=mode)
        if match is not None:
            for rank, row in enumerate(
                _fetch_fts(
                    conn,
                    match,
                    limit=_CANDIDATES,
                    kind=kind,
                    tag=tag,
                    date=date,
                    document_id=document_id,
                ),
                start=1,
            ):
                fts_hits[int(row["id"])] = {
                    "bm25_rank": rank,
                    "bm25_score": float(row["bm25_score"]),
                    "highlight": row["highlight"],
                }

    # Push document-level metadata filters into vector retrieval so the top-k
    # is computed among matching documents rather than globally (post-filtering
    # alone can drop a relevant document that ranks beyond the candidate cap).
    matching_doc_ids = _matching_document_ids(
        conn, kind=kind, tag=tag, date=date, document_id=document_id
    )

    vector_hits: dict[int, dict] = {}
    if mode in {"hybrid", "semantic"} and vector_store.count() > 0:
        # Skip vector retrieval entirely when filters match no documents.
        if matching_doc_ids is None or matching_doc_ids:
            vector = embedder.embed([query], kind="query")[0]
            where = None
            if matching_doc_ids is not None:
                where = {"document_id": {"$in": matching_doc_ids}}
            for rank, (chunk_id, similarity, _metadata) in enumerate(
                vector_store.query(vector, k=_CANDIDATES, where=where), start=1
            ):
                vector_hits[int(chunk_id)] = {
                    "vector_rank": rank,
                    "vector_score": float(similarity),
                }

    candidate_ids = list(dict.fromkeys([*fts_hits, *vector_hits]))
    chunks = _load_chunks(conn, candidate_ids)
    docs = _load_documents(
        conn, sorted({chunk["document_id"] for chunk in chunks.values()})
    )

    scored: list[dict] = []
    for chunk_id, chunk in chunks.items():
        doc = docs.get(chunk["document_id"])
        if doc is None or not _matches_filters(
            doc, kind=kind, tag=tag, date=date, document_id=document_id
        ):
            continue
        fts = fts_hits.get(chunk_id)
        vector = vector_hits.get(chunk_id)
        if fts is None and (vector is None or vector["vector_score"] <= 0):
            continue

        if mode == "keyword":
            if fts is None:
                continue
            score = 1.0 / (1.0 + max(0.0, fts["bm25_score"]))
        elif mode == "semantic":
            if vector is None:
                continue
            score = vector["vector_score"]
        else:
            score = 0.0
            if fts is not None:
                score += 1.0 / (_RRF_K + fts["bm25_rank"])
            if vector is not None:
                score += 1.0 / (_RRF_K + vector["vector_rank"])

        text = chunk["text"] or ""
        scored.append(
            _base_result(
                chunk,
                doc,
                vector_rank=vector["vector_rank"] if vector else None,
                vector_score=vector["vector_score"] if vector else None,
                bm25_rank=fts["bm25_rank"] if fts else None,
                bm25_score=fts["bm25_score"] if fts else None,
                highlight=fts["highlight"] if fts else None,
                matched_terms=[
                    token
                    for token in _tokens(query)
                    if token.lower() not in _STOPWORDS and _contains(text, token)
                ],
            )
        )
        scored[-1]["score"] = score

    scored.sort(
        key=lambda item: (
            -item["score"],
            -(item["bm25_rank"] or 0),
            -(item["vector_rank"] or 0),
            item["id"],
        )
    )
    results = scored[:limit]
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    return {
        "query": query,
        "mode": mode,
        "results": results,
        "counts": {
            "fts_candidates": len(fts_hits),
            "vector_candidates": len(vector_hits),
        },
    }