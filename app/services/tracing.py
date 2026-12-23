"""Persistent RAG tracing service (A5 tracing).

Records one row per important ask-pipeline operation so the path from question
to answer can be replayed later.  Each row stores a small JSON payload with
operation-specific metadata (never API keys or full document text).

Usage::

    from app.services.tracing import trace

    with trace(conn, "retrieve", conversation_id=conv_id,
               prompt_ref="rag.answer@1", model="gemini/gemini-2.5-flash",
               chunk_ids=[1, 2, 3]) as t:
        ... do retrieval ...
        t.set(payload={"candidates": 50, "selected": 8}, duration_ms=120)
        t.fail("vector store unreachable")   # only on error
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Iterator


def _now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def trace(
    conn: sqlite3.Connection,
    operation: str,
    *,
    conversation_id: int | None = None,
    message_id: int | None = None,
    prompt_ref: str | None = None,
    model: str | None = None,
    chunk_ids: list[int] | None = None,
    payload: dict[str, Any] | None = None,
) -> Iterator["TraceSpan"]:
    """Context manager that records a single trace event.

    The span is written when the block exits.  If an exception propagates, the
    event is recorded with the error message and re-raised.
    """
    span = TraceSpan(
        conn=conn,
        operation=operation,
        conversation_id=conversation_id,
        message_id=message_id,
        prompt_ref=prompt_ref,
        model=model,
        chunk_ids=chunk_ids or [],
        payload=dict(payload or {}),
        started_at=_now(),
    )
    try:
        yield span
    except Exception as exc:  # pragma: no cover - defensive
        span.error = str(exc)
        span.duration_ms = span._elapsed_ms()
        span.write()
        raise
    span.duration_ms = span._elapsed_ms()
    span.write()


class TraceSpan:
    """Mutable span built up during an operation, then written on exit."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        operation: str,
        conversation_id: int | None,
        message_id: int | None,
        prompt_ref: str | None,
        model: str | None,
        chunk_ids: list[int],
        payload: dict[str, Any],
        started_at: str,
    ):
        self.conn = conn
        self.operation = operation
        self.conversation_id = conversation_id
        self.message_id = message_id
        self.prompt_ref = prompt_ref
        self.model = model
        self.chunk_ids = chunk_ids
        self.payload = payload
        self.started_at = started_at
        self.error: str | None = None
        self.duration_ms: int | None = None
        self.tokens_in: int | None = None
        self.tokens_out: int | None = None

    def set(self, **fields: Any) -> None:
        """Update span fields mid-operation."""
        for key, value in fields.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.payload[key] = value

    def _elapsed_ms(self) -> int | None:
        if not self.started_at:
            return None
        try:
            start = datetime.fromisoformat(self.started_at)
            delta = datetime.now(UTC) - start
            return int(delta.total_seconds() * 1000)
        except ValueError:
            return None

    def write(self) -> None:
        """Persist this span as a trace_events row."""
        self.conn.execute(
            """
            INSERT INTO trace_events
                (conversation_id, message_id, operation, prompt_ref, model,
                 duration_ms, tokens_in, tokens_out, chunk_ids, payload, error, at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.conversation_id,
                self.message_id,
                self.operation,
                self.prompt_ref,
                self.model,
                self.duration_ms,
                self.tokens_in,
                self.tokens_out,
                json.dumps(self.chunk_ids),
                json.dumps(self.payload),
                self.error,
                _now(),
            ),
        )
        self.conn.commit()


def list_traces(
    conn: sqlite3.Connection,
    *,
    conversation_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return trace events, most recent first."""
    params: list[Any] = []
    where = ""
    if conversation_id is not None:
        where = "WHERE conversation_id = ?"
        params.append(conversation_id)
    rows = conn.execute(
        f"""
        SELECT * FROM trace_events {where}
        ORDER BY id DESC LIMIT ? OFFSET ?
        """,
        (*params, limit, offset),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("payload", "chunk_ids"):
        if d.get(key) is not None:
            try:
                d[key] = json.loads(d[key])
            except (json.JSONDecodeError, TypeError):
                d[key] = {} if key == "payload" else []
    return d
