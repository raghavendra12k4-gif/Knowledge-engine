"""Conversation memory: bounded previous-turn context for follow-ups (A5.6 B).

Only the last N messages are loaded, so old conversation never consumes
unlimited context. Messages survive restarts because they live in SQLite
(app/services/conversations.py).
"""

from __future__ import annotations

import sqlite3

from app.core.config import settings
from app.services import conversations as conversation_service


def fetch_recent_messages(
    conn: sqlite3.Connection,
    conversation_id: int,
    *,
    limit: int | None = None,
) -> list[dict]:
    """Return the last ``limit`` messages of a conversation, oldest first.

    Returns an empty list when the conversation does not exist.
    """
    if limit is None:
        limit = settings.memory_max_messages
    limit = max(1, int(limit))
    if conversation_service.get_conversation(conn, conversation_id) is None:
        return []
    all_messages = conversation_service.get_messages(conn, conversation_id)
    return all_messages[-limit:]


def build_conversation_history(messages: list[dict]) -> str:
    """Render recent messages as a plain transcript for the rewrite prompt.

    Assistant messages include their structured answer summary when present, so
    the model can see what was already said without treating it as evidence.
    """
    lines: list[str] = []
    for message in messages:
        role = (message.get("role") or "user").strip()
        content = (message.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{role.capitalize()}: {content}")
        answer = message.get("answer")
        if answer:
            missing = answer.get("missing_info") if isinstance(answer, dict) else None
            if missing:
                lines.append(f"  (Assistant noted missing information: {missing})")
    return "\n".join(lines)
