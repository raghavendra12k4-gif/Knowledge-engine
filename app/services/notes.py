"""Markdown notes, wikilinks and backlinks (Stage A6).

Notes are first-class documents (``documents.kind='note'``) stored as .md files
in ``data/notes/`` so they stay readable outside the app.  The editable text is
mirrored in ``notes.content``; chunks, FTS rows and vectors are maintained like
any other indexed document.

Saving a note re-chunks it and compares chunk text hashes: chunks that still
exist keep their ids and vectors, removed chunks lose their vectors, and only
new chunks are embedded.  That keeps long-note edits incremental instead of
re-embedding the whole note.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from datetime import date as date_cls
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.locators import dumps_locator
from app.services import indexing
from app.services.chunk import chunk_text_document
from app.services.documents import (
    create_document,
    delete_document,
    get_document,
    set_status,
    update_document,
)

logger = logging.getLogger(__name__)

_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")
_WIKILINK_SPLIT_RE = re.compile(
    r"\[\[([^\]\n]*?)(?:\|([^\]\n]*))?\]\]", re.IGNORECASE
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_TITLE = 200


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
    return slug[:120] or "note"


def _unique_slug(conn: sqlite3.Connection, base: str) -> str:
    slug = base
    counter = 2
    while conn.execute("SELECT 1 FROM notes WHERE slug = ?", (slug,)).fetchone():
        slug = f"{base}-{counter}"
        counter += 1
    return slug


def _note_row(conn: sqlite3.Connection, document_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT document_id, title, slug, content, created_at, updated_at "
        "FROM notes WHERE document_id = ?",
        (document_id,),
    ).fetchone()


def _excerpt(content: str, limit: int = 220) -> str:
    return " ".join((content or "").split())[:limit]


def _parse_links(content: str) -> list[tuple[int, str, str]]:
    """Return (line_number, target_base, full_raw) for every wikilink."""
    links: list[tuple[int, str, str]] = []
    for line_number, line in enumerate((content or "").splitlines(), start=1):
        for match in _WIKILINK_RE.finditer(line):
            raw = match.group(1).strip()
            if not raw:
                continue
            target = raw.split("|", 1)[0].strip()
            if target:
                links.append((line_number, target, raw))
    return links


def _resolve_target(conn: sqlite3.Connection, title: str) -> sqlite3.Row | None:
    """Resolve a wikilink target to a note first, then any document by title."""
    row = conn.execute(
        "SELECT d.id, d.title FROM notes n "
        "JOIN documents d ON d.id = n.document_id "
        "WHERE lower(n.title) = lower(?) ORDER BY d.id LIMIT 1",
        (title,),
    ).fetchone()
    if row is not None:
        return row
    return conn.execute(
        "SELECT id, title FROM documents WHERE lower(title) = lower(?) "
        "ORDER BY id LIMIT 1",
        (title,),
    ).fetchone()


def _replace_note_links(
    conn: sqlite3.Connection, document_id: int, content: str
) -> None:
    conn.execute("DELETE FROM note_links WHERE source_document_id = ?", (document_id,))
    now = _now()
    for line_number, target, _raw in _parse_links(content):
        resolved = _resolve_target(conn, target)
        conn.execute(
            """INSERT INTO note_links
                   (source_document_id, target_document_id, target_title, raw_target,
                    line_start, line_end, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(source_document_id, line_start, line_end, raw_target)
               DO UPDATE SET target_document_id = excluded.target_document_id,
                             target_title = excluded.target_title""",
            (
                document_id,
                resolved["id"] if resolved is not None else None,
                resolved["title"] if resolved is not None else target,
                target,
                line_number,
                line_number,
                now,
            ),
        )


def _retarget_unresolved(conn: sqlite3.Connection, document_id: int) -> None:
    """Point unresolved links at a note/document created with that title."""
    row = conn.execute(
        "SELECT title FROM documents WHERE id = ?", (document_id,)
    ).fetchone()
    if row is None:
        return
    conn.execute(
        """UPDATE note_links
              SET target_document_id = ?, target_title = ?
            WHERE target_document_id IS NULL
              AND lower(target_title) = lower(?)""",
        (document_id, row["title"], row["title"]),
    )


def _replace_wikilink_title(
    content: str, old_title: str, new_title: str
) -> tuple[str, int]:
    def replace(match: re.Match[str]) -> str:
        target = match.group(1).strip()
        if target.casefold() != old_title.casefold():
            return match.group(0)
        alias = match.group(2)
        suffix = f"|{alias}" if alias else ""
        return f"[[{new_title}{suffix}]]"

    return _WIKILINK_SPLIT_RE.subn(replace, content)


def _rewrite_incoming_links(
    conn: sqlite3.Connection, document_id: int, old_title: str, new_title: str
) -> None:
    """Rewrite [[Old]] links in other notes when a note is renamed."""
    rows = conn.execute(
        "SELECT source_document_id FROM note_links "
        "WHERE target_document_id = ? AND lower(raw_target) = lower(?)",
        (document_id, old_title),
    ).fetchall()
    for row in rows:
        source_id = row["source_document_id"]
        if source_id == document_id:
            continue
        source_doc = get_document(conn, source_id)
        if source_doc is None:
            continue
        if source_doc["kind"] != "note":
            logger.warning(
                "Not rewriting wikilink in non-note document %s during rename",
                source_id,
            )
            continue
        source_note = _note_row(conn, source_id)
        if source_note is None:
            continue
        updated, count = _replace_wikilink_title(
            source_note["content"], old_title, new_title
        )
        if count:
            _persist_note(conn, source_id, updated, source_doc["title"])


def _replace_chunk_rows(
    conn: sqlite3.Connection,
    document_id: int,
    new_chunks: list[Any],
    title: str,
) -> tuple[list[tuple[int, Any]], list[int], list[int]]:
    """Replace chunks for a document, keeping unchanged chunks and vectors.

    Returns (kept pairs, new chunk ids, removed chunk ids).  Kept chunks keep
    their row id (and therefore their embedding) even when their ordinal shifts.
    """
    old_rows = conn.execute(
        "SELECT id, ordinal, text FROM chunks WHERE document_id = ? ORDER BY ordinal",
        (document_id,),
    ).fetchall()
    buckets: dict[str, list[int]] = {}
    for row in old_rows:
        buckets.setdefault(_hash_text(row["text"]), []).append(row["id"])

    kept: list[tuple[int, Any]] = []
    new_only: list[Any] = []
    for chunk in new_chunks:
        ids = buckets.get(_hash_text(chunk.text))
        if ids:
            kept.append((ids.pop(0), chunk))
        else:
            new_only.append(chunk)

    kept_ids = {chunk_id for chunk_id, _ in kept}
    removed = [row["id"] for row in old_rows if row["id"] not in kept_ids]

    for chunk_id in removed:
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))

    # Temporarily move existing ordinals out of the UNIQUE range before renumbering.
    if kept:
        conn.execute(
            "UPDATE chunks SET ordinal = -ordinal - 1 WHERE document_id = ?",
            (document_id,),
        )

    for chunk_id, chunk in kept:
        conn.execute(
            """UPDATE chunks
                  SET ordinal = ?, text = ?, heading_path = ?, page_start = ?,
                      page_end = ?, locator = ?, token_count = ?, confidence = ?,
                      flagged = 0, text_source = ?
                WHERE id = ?""",
            (
                chunk.ordinal,
                chunk.text,
                chunk.heading_path,
                chunk.page_start,
                chunk.page_end,
                dumps_locator(chunk.locator),
                chunk.token_count,
                chunk.confidence,
                chunk.text_source,
                chunk_id,
            ),
        )

    new_ids: list[int] = []
    for chunk in new_only:
        cur = conn.execute(
            """INSERT INTO chunks
                   (document_id, ordinal, text, heading_path, page_start, page_end,
                    locator, token_count, confidence, flagged, text_source,
                    embed_model, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, NULL, ?)""",
            (
                document_id,
                chunk.ordinal,
                chunk.text,
                chunk.heading_path,
                chunk.page_start,
                chunk.page_end,
                dumps_locator(chunk.locator),
                chunk.token_count,
                chunk.confidence,
                chunk.text_source,
                _now(),
            ),
        )
        chunk_id = cur.lastrowid
        new_ids.append(chunk_id)
        conn.execute(
            """INSERT INTO chunks_fts
                   (chunk_id, document_id, title, heading_path, text)
               VALUES (?, ?, ?, ?, ?)""",
            (
                chunk_id,
                document_id,
                title,
                chunk.heading_path or "",
                chunk.text,
            ),
        )

    # Existing FTS rows keep their text but must follow a rename.
    conn.execute(
        "UPDATE chunks_fts SET title = ? WHERE document_id = ?",
        (title, document_id),
    )
    return kept, new_ids, removed


def _write_note_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _reindex_note(
    conn: sqlite3.Connection, new_ids: list[int], removed_ids: list[int]
) -> None:
    store = indexing.get_vector_store()
    try:
        if removed_ids:
            store.delete([str(chunk_id) for chunk_id in removed_ids])
        if new_ids:
            indexing.index_chunk_ids(conn, new_ids)
    except Exception:
        logger.exception(
            "Failed to reindex note chunks; run /api/embeddings/rebuild"
        )


def _persist_note(
    conn: sqlite3.Connection, document_id: int, content: str, title: str
) -> dict[str, int]:
    doc = get_document(conn, document_id)
    if doc is None:
        raise KeyError(document_id)
    path = Path(doc["path"])
    new_chunks = chunk_text_document(content, document_id=document_id, kind="note")
    _kept, new_ids, removed_ids = _replace_chunk_rows(
        conn, document_id, new_chunks, title
    )
    now = _now()
    conn.execute(
        "UPDATE notes SET content = ?, title = ?, updated_at = ? "
        "WHERE document_id = ?",
        (content, title, now, document_id),
    )
    conn.execute(
        "UPDATE documents SET title = ?, updated_at = ? WHERE id = ?",
        (title, now, document_id),
    )
    _replace_note_links(conn, document_id, content)
    _write_note_file(path, content)
    conn.commit()
    _reindex_note(conn, new_ids, removed_ids)
    return {"kept": len(_kept), "new": len(new_ids), "removed": len(removed_ids)}


def _link_payload(row: sqlite3.Row, *, target_is_source: bool) -> dict[str, Any]:
    if target_is_source:
        return {
            "document_id": row["document_id"],
            "title": row["title"],
            "line_start": row["line_start"],
            "line_end": row["line_end"],
            "raw_target": row["raw_target"],
        }
    return {
        "document_id": row["document_id"],
        "title": row["title"] or row["target_title"],
        "resolved": row["target_document_id"] is not None,
        "line_start": row["line_start"],
        "line_end": row["line_end"],
        "raw_target": row["raw_target"],
    }


def _note_payload(conn: sqlite3.Connection, document_id: int) -> dict[str, Any] | None:
    doc = get_document(conn, document_id)
    if doc is None:
        return None
    note = _note_row(conn, document_id)
    outgoing = [
        _link_payload(row, target_is_source=False)
        for row in conn.execute(
            """SELECT l.id, l.target_document_id, l.target_title, l.raw_target,
                      l.line_start, l.line_end, d.id AS document_id, d.title AS title
               FROM note_links l
               LEFT JOIN documents d ON d.id = l.target_document_id
               WHERE l.source_document_id = ?
               ORDER BY l.line_start, l.line_end""",
            (document_id,),
        )
    ]
    backlinks = [
        _link_payload(row, target_is_source=True)
        for row in conn.execute(
            """SELECT l.id, l.target_document_id, l.target_title, l.raw_target,
                      l.line_start, l.line_end, d.id AS document_id, d.title AS title
               FROM note_links l
               JOIN documents d ON d.id = l.source_document_id
               WHERE l.target_document_id = ?
               ORDER BY l.line_start, l.line_end""",
            (document_id,),
        )
    ]
    chunk_count = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
    ).fetchone()[0]
    return {
        "document": doc,
        "note": None
        if note is None
        else {
            "document_id": note["document_id"],
            "title": note["title"],
            "slug": note["slug"],
            "content": note["content"],
            "created_at": note["created_at"],
            "updated_at": note["updated_at"],
        },
        "outgoing": outgoing,
        "backlinks": backlinks,
        "chunk_count": chunk_count,
        "backlink_count": len(backlinks),
    }


def get_note(conn: sqlite3.Connection, document_id: int) -> dict[str, Any] | None:
    return _note_payload(conn, document_id)


def create_note(
    conn: sqlite3.Connection,
    *,
    title: str | None,
    content: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    title = (title or "").strip()[:_MAX_TITLE] or "Untitled note"
    content = content or ""
    slug = _unique_slug(conn, _slugify(title))
    path = settings.notes_dir / f"{slug}.md"
    _write_note_file(path, content)
    try:
        doc = create_document(
            conn,
            kind="note",
            title=title,
            path=str(path),
            file_hash=None,
            mime="text/markdown",
            size_bytes=len(content.encode("utf-8")),
            tags=tags or [],
        )
        set_status(conn, doc["id"], "ready")
        now = _now()
        conn.execute(
            """INSERT INTO notes
                   (document_id, title, slug, content, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (doc["id"], title, slug, content, now, now),
        )
        chunks = chunk_text_document(content, document_id=doc["id"], kind="note")
        _kept, new_ids, removed_ids = _replace_chunk_rows(
            conn, doc["id"], chunks, title
        )
        _replace_note_links(conn, doc["id"], content)
        _retarget_unresolved(conn, doc["id"])
        conn.commit()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    _reindex_note(conn, new_ids, removed_ids)
    return _note_payload(conn, doc["id"])


def update_note(
    conn: sqlite3.Connection,
    document_id: int,
    *,
    content: str | None = None,
    title: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any] | None:
    doc = get_document(conn, document_id)
    if doc is None or doc["kind"] != "note":
        return None
    note = _note_row(conn, document_id)
    if note is None:
        return None
    old_title = note["title"]
    new_title = (title.strip()[:_MAX_TITLE] if title is not None else old_title) or old_title
    new_content = note["content"] if content is None else content

    if tags is not None:
        update_document(conn, document_id, tags=[str(tag) for tag in tags])

    if new_title != old_title:
        _rewrite_incoming_links(conn, document_id, old_title, new_title)

    if new_content != note["content"] or new_title != old_title:
        _persist_note(conn, document_id, new_content, new_title)
        if new_title != old_title:
            _retarget_unresolved(conn, document_id)
            conn.execute(
                """UPDATE note_links
                      SET raw_target = ?, target_title = ?
                    WHERE target_document_id = ?""",
                (new_title, new_title, document_id),
            )
            conn.commit()
    return _note_payload(conn, document_id)


def delete_note(conn: sqlite3.Connection, document_id: int) -> bool:
    doc = get_document(conn, document_id)
    if doc is None or doc["kind"] != "note":
        return False
    return delete_document(conn, document_id)


def list_notes(
    conn: sqlite3.Connection,
    *,
    query: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    where = ""
    params: list[Any] = []
    if query:
        where = " WHERE n.title LIKE ? OR n.content LIKE ?"
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        params = [pattern, pattern]
    params.extend([max(1, min(limit, 200)), max(0, offset)])
    rows = conn.execute(
        f"""SELECT n.document_id, n.title, n.slug, n.content, n.updated_at,
                   d.created_at, d.tags,
                   (SELECT COUNT(*) FROM chunks c WHERE c.document_id = n.document_id)
                       AS chunk_count,
                   (SELECT COUNT(*) FROM note_links l
                    WHERE l.target_document_id = n.document_id) AS backlink_count
            FROM notes n
            JOIN documents d ON d.id = n.document_id
            {where}
            ORDER BY n.updated_at DESC
            LIMIT ? OFFSET ?""",
        params,
    ).fetchall()
    return [
        {
            "document_id": row["document_id"],
            "title": row["title"],
            "slug": row["slug"],
            "excerpt": _excerpt(row["content"]),
            "tags": json.loads(row["tags"] or "[]"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "chunk_count": row["chunk_count"],
            "backlink_count": row["backlink_count"],
        }
        for row in rows
    ]


def suggest_notes(
    conn: sqlite3.Connection, query: str, limit: int = 20
) -> list[dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        rows = conn.execute(
            """SELECT n.document_id, n.title, n.slug, n.updated_at
               FROM notes n ORDER BY n.updated_at DESC LIMIT ?""",
            (max(1, min(limit, 50)),),
        ).fetchall()
    else:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = conn.execute(
            """SELECT n.document_id, n.title, n.slug, n.updated_at
               FROM notes n WHERE n.title LIKE ? ESCAPE '\\'
               ORDER BY n.updated_at DESC LIMIT ?""",
            (f"%{escaped}%", max(1, min(limit, 50))),
        ).fetchall()
    return [
        {
            "document_id": row["document_id"],
            "title": row["title"],
            "slug": row["slug"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def get_or_create_daily_note(
    conn: sqlite3.Connection, day: date_cls
) -> dict[str, Any] | None:
    title = f"Daily note {day.isoformat()}"
    row = conn.execute(
        "SELECT document_id FROM notes WHERE title = ?", (title,)
    ).fetchone()
    if row is not None:
        return _note_payload(conn, row["document_id"])
    created = create_note(
        conn,
        title=title,
        content=f"# Daily note {day.isoformat()}\n",
        tags=["daily"],
    )
    return _note_payload(conn, created["document"]["id"])


def parse_daily_date(value: str | None) -> date_cls:
    if not value:
        return date_cls.today()
    if not _DATE_RE.match(value):
        raise ValueError("date must use YYYY-MM-DD")
    try:
        return date_cls.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid date") from exc