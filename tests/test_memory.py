"""Tests for conversation memory (A5.6 B)."""

import pytest

from app.core.db import connect, run_migrations
from app.services import conversations as conversation_service
from app.services.memory import build_conversation_history, fetch_recent_messages


@pytest.fixture()
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    run_migrations(c)
    yield c
    c.close()


def test_fetch_recent_messages_bounded(conn):
    conv = conversation_service.create_conversation(conn, title="Long")
    for i in range(25):
        conversation_service.save_user_message(conn, conv["id"], f"user turn {i}")
        conversation_service.save_assistant_message(
            conn, conv["id"], f"assistant turn {i}"
        )

    recent = fetch_recent_messages(conn, conv["id"], limit=6)
    assert len(recent) == 6
    assert recent[0]["content"] == "user turn 22"
    assert recent[-1]["content"] == "assistant turn 24"


def test_fetch_recent_messages_default_limit(conn):
    conv = conversation_service.create_conversation(conn, title="Default")
    conversation_service.save_user_message(conn, conv["id"], "only turn")
    recent = fetch_recent_messages(conn, conv["id"])
    assert len(recent) == 1


def test_fetch_missing_conversation_is_empty(conn):
    assert fetch_recent_messages(conn, 9999) == []


def test_build_conversation_history_format(conn):
    conv = conversation_service.create_conversation(conn, title="History")
    conversation_service.save_user_message(conn, conv["id"], "Explain recursion.")
    conversation_service.save_assistant_message(
        conn, conv["id"], "Recursion is a function calling itself.",
        answer={"missing_info": ""},
    )
    messages = fetch_recent_messages(conn, conv["id"])
    text = build_conversation_history(messages)
    assert "User: Explain recursion." in text
    assert "Assistant: Recursion is a function calling itself." in text
