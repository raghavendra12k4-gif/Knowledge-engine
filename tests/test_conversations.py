import pytest

from app.core.db import connect, run_migrations
from app.services import conversations as conversation_service


def must(value):
    assert value is not None, "expected a conversation but got None"
    return value


@pytest.fixture()
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    run_migrations(c)
    yield c
    c.close()


def test_migration_tables(conn):
    tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"conversations", "messages"} <= tables


def test_create_get_list(conn):
    c = conversation_service.create_conversation(conn, title="Polymorphism")
    assert c["title"] == "Polymorphism"
    assert c["created_at"] and c["updated_at"]
    assert must(conversation_service.get_conversation(conn, c["id"]))["id"] == c["id"]
    assert conversation_service.get_conversation(conn, 9999) is None
    assert must(conversation_service.create_conversation(conn))["title"] == "New conversation"
    assert len(conversation_service.list_conversations(conn)) == 2


def test_list_ordering_most_recent_first(conn):
    a = conversation_service.create_conversation(conn, title="a")
    conversation_service.create_conversation(conn, title="b")
    conversation_service.save_user_message(conn, a["id"], "touch a")
    ids = [c["id"] for c in conversation_service.list_conversations(conn)]
    assert ids[0] == a["id"]


def test_messages_belong_to_conversation(conn):
    c1 = conversation_service.create_conversation(conn, title="one")
    c2 = conversation_service.create_conversation(conn, title="two")
    conversation_service.save_user_message(conn, c1["id"], "hello one")
    conversation_service.save_assistant_message(conn, c1["id"], "reply one", answer={"value": 1})
    conversation_service.save_user_message(conn, c2["id"], "hello two")

    assert [m["content"] for m in conversation_service.get_messages(conn, c1["id"])] == [
        "hello one",
        "reply one",
    ]
    assert [m["content"] for m in conversation_service.get_messages(conn, c2["id"])] == [
        "hello two",
    ]


def test_assistant_answer_stored_as_json(conn):
    c = conversation_service.create_conversation(conn, title="with answer")
    msg = conversation_service.save_assistant_message(
        conn, c["id"], "structured answer", answer={"text": "a", "sources": [1, 2]}
    )
    assert msg["role"] == "assistant"
    assert msg["answer"] == {"text": "a", "sources": [1, 2]}


def test_save_unknown_conversation_returns_none(conn):
    assert conversation_service.save_user_message(conn, 9999, "x") is None
    assert conversation_service.save_assistant_message(conn, 9999, "x") is None


def test_update_timestamp_when_saving(conn):
    c = conversation_service.create_conversation(conn, title="touch")
    original = c["updated_at"]
    conversation_service.save_user_message(conn, c["id"], "after")
    updated = must(conversation_service.get_conversation(conn, c["id"]))
    assert updated["updated_at"] >= original


def test_delete_conversation_cascades_messages(conn):
    c = conversation_service.create_conversation(conn, title="delete me")
    conversation_service.save_user_message(conn, c["id"], "a")
    conversation_service.save_assistant_message(conn, c["id"], "b")
    assert conversation_service.delete_conversation(conn, c["id"]) is True
    assert conversation_service.get_conversation(conn, c["id"]) is None
    assert conversation_service.get_messages(conn, c["id"]) == []
    # deleting again is a no-op False
    assert conversation_service.delete_conversation(conn, c["id"]) is False


def test_reopen_conversation_keeps_history(conn):
    """Follow-up context: history is persisted and returned in order."""
    c = conversation_service.create_conversation(conn, title="Chaining")
    for text, role, answer in [
        ("What is polymorphism?", "user", None),
        ("Polymorphism is...", "assistant", {"types": ["compile-time", "runtime"]}),
        ("Explain its types", "user", None),
        ("Runtime and compile-time...", "assistant", None),
        ("Give me a Python example", "user", None),
        ("Here is one...", "assistant", None),
    ]:
        if role == "user":
            conversation_service.save_user_message(conn, c["id"], text)
        else:
            conversation_service.save_assistant_message(conn, c["id"], text, answer=answer)

    messages = conversation_service.get_messages(conn, c["id"])
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[1]["answer"] == {"types": ["compile-time", "runtime"]}
    assert [m["content"] for m in messages][-1] == "Here is one..."
    # History survives re-reading the conversation.
    assert must(conversation_service.get_conversation(conn, c["id"]))["id"] == c["id"]


def test_api_lifecycle(client):
    created = client.post("/api/conversations", params={"title": "Chat"})
    assert created.status_code == 200
    conv_id = created.json()["id"]

    listed = client.get("/api/conversations")
    assert listed.status_code == 200
    assert any(c["id"] == conv_id for c in listed.json()["conversations"])

    detail = client.get(f"/api/conversations/{conv_id}")
    assert detail.status_code == 200
    assert detail.json()["conversation"]["id"] == conv_id
    assert detail.json()["messages"] == []

    # 404 for unknown conversation
    assert client.get("/api/conversations/9999").status_code == 404
    assert client.delete("/api/conversations/9999").status_code == 404
