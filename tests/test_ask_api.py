"""Integration tests for the Ask pipeline (A5.6 A + B end to end)."""

import json
import re
import time

from app.providers.llm.base import LLMResponse
from app.services import ask as ask_service
from app.services.verification import verify_answer


def _upload(client, name, content, mime="text/markdown"):
    response = client.post(
        "/api/documents/upload", files={"file": (name, content, mime)}
    )
    assert response.status_code == 200, response.text
    return response.json()["document"]["id"]


def _wait_ready(client, doc_id, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] not in ("queued", "processing"):
            return doc
        time.sleep(0.05)
    return client.get(f"/api/documents/{doc_id}").json()


def _sse_events(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


class _FakeLLM:
    """Deterministic stand-in for the configured provider."""

    name = "fake"
    model = "fake"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, messages, *, system=None, schema=None):
        self.calls.append(
            {"messages": messages, "system": system or "", "schema": schema}
        )
        text = "\n".join(m.get("content", "") for m in messages)
        if system and system.startswith("You rewrite"):
            match = re.search(r"Follow-up question:\s*\n(.+)", text)
            query = match.group(1).strip() if match else text[-120:]
            return LLMResponse(
                text=json.dumps({"query": query}),
                provider="fake",
                model="fake",
            )
        return LLMResponse(
            text=json.dumps(
                {
                    "answer_markdown": "Supervised learning uses labelled training data. [S1]",
                    "claims": [
                        {
                            "text": "Supervised learning uses labelled training data.",
                            "source_ids": ["S1"],
                            "quote": "labelled training data",
                        }
                    ],
                    "missing_info": "",
                    "confidence": 0.9,
                }
            ),
            provider="fake",
            model="fake",
        )


def test_ask_returns_structured_answer(client, monkeypatch):
    fake = _FakeLLM()
    monkeypatch.setattr(ask_service, "get_llm_provider", lambda: fake)

    doc_id = _upload(
        client,
        "ml.md",
        b"supervised learning uses labelled training data to predict outcomes\n",
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    response = client.post(
        "/api/ask",
        json={"question": "What is supervised learning?", "conversation_id": None},
    )
    assert response.status_code == 200, response.text
    events = _sse_events(response.text)
    types = [e["type"] for e in events]
    assert "started" in types
    assert "sources" in types
    assert "completed" in types

    complete = [e for e in events if e["type"] == "completed"][0]
    answer_payload = complete["answer"]["answer"]
    assert answer_payload["answer_markdown"]
    assert complete["answer"]["verification"]
    assert len(complete["sources"]) >= 1
    assert complete["sources"][0]["source_id"] == "S1"

    # Both messages persisted in the new conversation.
    conversations = client.get("/api/conversations").json()["conversations"]
    conv_id = conversations[0]["id"]
    detail = client.get(f"/api/conversations/{conv_id}")
    assert detail.status_code == 200
    roles = [m["role"] for m in detail.json()["messages"]]
    assert roles == ["user", "assistant"]
    assert detail.json()["messages"][0]["content"] == "What is supervised learning?"

    # The rewrite step was invoked with structured output requested.
    rewrite_calls = [c for c in fake.calls if c["system"].startswith("You rewrite")]
    assert rewrite_calls, "query rewrite should have been called"


def test_ask_abstains_when_no_evidence(client, monkeypatch):
    fake = _FakeLLM()
    monkeypatch.setattr(ask_service, "get_llm_provider", lambda: fake)

    _upload(client, "ml.md", b"supervised learning uses labelled training data\n")
    # Wait is not strictly needed for the abstention path, but indexing is async.
    # Give the worker a moment; the abstention path triggers on empty results.
    response = client.post(
        "/api/ask",
        json={"question": "quantum gravity twistor theory", "conversation_id": None},
    )
    assert response.status_code == 200, response.text
    events = _sse_events(response.text)
    types = [e["type"] for e in events]
    assert "abstained" in types
    assert "completed" in types
    assert not any(e["type"] == "token" for e in events)

    abstained = [e for e in events if e["type"] == "abstained"][0]
    assert "I don't have enough information" in abstained["missing_info"]
    assert abstained["research_action"]["label"] == "Research this on the web"
    assert abstained["research_action"]["enabled"] is False

    answer_calls = [c for c in fake.calls if not c["system"].startswith("You rewrite")]
    assert not answer_calls, "no generation should happen when abstaining"


def test_ask_follow_up_keeps_context(client, monkeypatch):
    fake = _FakeLLM()
    monkeypatch.setattr(ask_service, "get_llm_provider", lambda: fake)

    doc_id = _upload(
        client,
        "ml.md",
        b"supervised learning uses labelled training data to predict outcomes\n",
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    first = client.post(
        "/api/ask",
        json={"question": "What is supervised learning?", "conversation_id": None},
    )
    assert first.status_code == 200
    conversations = client.get("/api/conversations").json()["conversations"]
    conv_id = conversations[0]["id"]

    second = client.post(
        "/api/ask",
        json={"question": "What are its disadvantages?", "conversation_id": conv_id},
    )
    assert second.status_code == 200, second.text

    # The rewrite call for the follow-up must have seen the conversation history.
    rewrite_calls = [c for c in fake.calls if c["system"].startswith("You rewrite")]
    assert len(rewrite_calls) == 2
    history = rewrite_calls[1]["messages"][0]["content"]
    assert "Explain" in history or "supervised learning" in history.lower()

    # Both turns persisted in the same conversation.
    detail = client.get(f"/api/conversations/{conv_id}")
    roles = [m["role"] for m in detail.json()["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]


def test_ask_stores_and_streams_policy_final_answer(client, monkeypatch):
    class RemovePolicyFake(_FakeLLM):
        def generate(self, messages, *, system=None, schema=None):
            if system and system.startswith("You rewrite"):
                return super().generate(messages, system=system, schema=schema)
            return LLMResponse(
                text=json.dumps(
                    {
                        "answer_markdown": (
                            "Supervised learning uses labelled training data. "
                            "The model is made of cheese."
                        ),
                        "claims": [
                            {
                                "text": "Supervised learning uses labelled training data",
                                "source_ids": ["S1"],
                                "quote": "Supervised learning uses labelled training data",
                            },
                            {
                                "text": "The model is made of cheese",
                                "source_ids": ["S1"],
                                "quote": "a fabricated quote that is not in the source",
                            },
                        ],
                        "missing_info": "",
                        "confidence": 0.9,
                    }
                ),
                provider="fake",
                model="fake",
            )

    monkeypatch.setattr(ask_service, "get_llm_provider", lambda: RemovePolicyFake())
    monkeypatch.setattr(
        ask_service,
        "verify_answer",
        lambda answer, sources, policy="mark": verify_answer(answer, sources, policy="remove"),
    )

    doc_id = _upload(client, "ml.md", b"supervised learning uses labelled training data\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"
    response = client.post(
        "/api/ask",
        json={"question": "What is supervised learning?", "conversation_id": None},
    )
    assert response.status_code == 200, response.text
    events = _sse_events(response.text)
    complete = [e for e in events if e["type"] == "completed"][0]
    final_markdown = complete["answer"]["answer"]["answer_markdown"]
    assert "Supervised learning uses labelled training data" in final_markdown
    assert "The model is made of cheese" not in final_markdown
    assert complete["answer"]["verification"]["counts"]["removed"] == 1

    # The persisted assistant message matches what was streamed to the user.
    conversations = client.get("/api/conversations").json()["conversations"]
    conv_id = conversations[0]["id"]
    detail = client.get(f"/api/conversations/{conv_id}")
    assistant = [m for m in detail.json()["messages"] if m["role"] == "assistant"][0]
    assert assistant["content"] == final_markdown
