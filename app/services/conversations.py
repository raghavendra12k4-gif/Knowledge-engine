"""Conversation and message persistence for follow-up questions.

Conversations group messages so the application can remember prior turns.
Messages are appended to a conversation; saving a message bumps the
conversation's ``updated_at`` so the most recently active conversations sort
first.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_dict(row) -> dict:
    d = dict(row)
    if "answer" in d and d["answer"] is not None:
        try:
            d["answer"] = json.loads(d["answer"])
        except (json.JSONDecodeError, TypeError):
            logger.warning("Could not parse answer JSON for message %s", d.get("id"))
    return d


def create_conversation(conn: sqlite3.Connection, *, title: str | None = None) -> dict:
    """Insert a new conversation and return it as a dict."""
    now = _now()
    cur = conn.execute(
        "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
        (title or "New conversation", now, now),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cur.lastrowid,)).fetchone()
    if row is None:  # pragma: no cover - defensive
        raise RuntimeError("conversation row missing right after insert")
    return _row_to_dict(row)


def list_conversations(
    conn: sqlite3.Connection, *, limit: int = 100, offset: int = 0
) -> list[dict]:
    """Return conversations ordered by most recently updated first."""
    rows = conn.execute(
        "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_conversation(conn: sqlite3.Connection, conversation_id: int) -> dict | None:
    """Return a single conversation by id, or None when it does not exist."""
    row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return None if row is None else _row_to_dict(row)


def get_messages(conn: sqlite3.Connection, conversation_id: int) -> list[dict]:
    """Return all messages of a conversation in chronological order."""
    rows = conn.execute(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
        (conversation_id,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _touch(conn: sqlite3.Connection, conversation_id: int) -> None:
    conn.execute(
        "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conversation_id)
    )


def save_user_message(
    conn: sqlite3.Connection, conversation_id: int, content: str
) -> dict:
    """Append a user message and refresh the conversation timestamp."""
    if get_conversation(conn, conversation_id) is None:
        return None
    now = _now()
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, created_at) "
        "VALUES (?, 'user', ?, ?)",
        (conversation_id, content, now),
    )
    _touch(conn, conversation_id)
    conn.commit()
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _row_to_dict(row)


def save_assistant_message(
    conn: sqlite3.Connection,
    conversation_id: int,
    content: str,
    *,
    answer: dict | None = None,
) -> dict:
    """Append an assistant message (with optional structured answer JSON)."""
    if get_conversation(conn, conversation_id) is None:
        return None
    now = _now()
    answer_json = json.dumps(answer) if answer is not None else None
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, answer, created_at) "
        "VALUES (?, 'assistant', ?, ?, ?)",
        (conversation_id, content, answer_json, now),
    )
    _touch(conn, conversation_id)
    conn.commit()
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _row_to_dict(row)


def delete_conversation(conn: sqlite3.Connection, conversation_id: int) -> bool:
    """Delete a conversation and all of its messages. Returns False if missing."""
    if get_conversation(conn, conversation_id) is None:
        return False
    conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    conn.commit()
    return True
