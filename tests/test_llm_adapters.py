"""Adapter tests for the LLM provider contract using mocked HTTP responses."""

import json

import httpx

from app.providers.llm.gemini import GeminiProvider
from app.providers.llm.ollama import OllamaProvider


def _mock_client(provider: object, handler) -> httpx.Client:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider._client = client  # type: ignore[attr-defined]
    return client


def _gemini_response(text: str = '{"query": "standalone"}') -> dict:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2},
    }


def test_gemini_generate_forwards_system_and_schema(monkeypatch):
    provider = GeminiProvider(api_key="test-key", model="gemini-test")
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_gemini_response())

    _mock_client(provider, handler)

    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    response = provider.generate(
        [{"role": "user", "content": "rewrite this"}],
        system="You rewrite questions.",
        schema=schema,
    )

    assert response.text == '{"query": "standalone"}'
    body = captured["body"]
    assert body["systemInstruction"] == {
        "role": "system",
        "parts": [{"text": "You rewrite questions."}],
    }
    assert body["contents"][0]["role"] == "user"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseSchema"] == schema


def test_gemini_generate_includes_system_messages_from_list():
    provider = GeminiProvider(api_key="test-key", model="gemini-test")
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_gemini_response())

    _mock_client(provider, handler)

    provider.generate(
        [
            {"role": "system", "content": "from list"},
            {"role": "user", "content": "hello"},
        ]
    )

    body = captured["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "from list"
    assert [c["role"] for c in body["contents"]] == ["user"]


def test_ollama_generate_forwards_system_and_schema():
    provider = OllamaProvider(host="http://ollama.test", model="llama-test")
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    _mock_client(provider, handler)

    schema = {"type": "object"}
    response = provider.generate(
        [{"role": "user", "content": "hello"}],
        system="You are helpful.",
        schema=schema,
    )

    assert response.text == "ok"
    assert captured["body"]["messages"][0] == {
        "role": "system",
        "content": "You are helpful.",
    }
    assert captured["body"]["messages"][1] == {"role": "user", "content": "hello"}
    assert captured["body"]["format"] == schema
