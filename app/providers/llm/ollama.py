"""Ollama adapter for the LLM provider interface.

Talks to a local Ollama server (default ``http://localhost:11434``) through its
``/api/chat`` REST endpoint using ``httpx``.  Ollama's native ``format`` field
is used for structured JSON output when a schema is provided.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.core.config import settings
from app.providers.llm.base import (
    LLMInvalidResponse,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMUnavailableError,
    _normalize_messages,
)


class OllamaProvider(LLMProvider):
    """Local Ollama chat adapter."""

    name = "ollama"

    def __init__(
        self,
        host: str | None = None,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ):
        self.host = (host or settings.ollama_host).rstrip("/")
        self._model = model or settings.llm_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._client = httpx.Client(timeout=self.timeout_seconds)

    @property
    def model(self) -> str:
        return self._model

    def _url(self, path: str) -> str:
        return f"{self.host}{path}"

    def generate(
        self,
        messages,
        *,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        norm = _normalize_messages(messages)
        if system:
            norm = [LLMMessage(role="system", content=system), *norm]
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in norm],
            "stream": False,
        }
        if schema is not None:
            body["format"] = schema
        if tools:
            body["tools"] = tools
        body["options"] = {"temperature": 0.2}

        try:
            response = self._client.post(self._url("/api/chat"), json=body)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(f"Cannot connect to Ollama at {self.host}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"Ollama request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Ollama request failed: {exc}") from exc

        if response.status_code == 404:
            detail = self._error_detail(response)
            raise LLMUnavailableError(f"Ollama model unavailable ({self._model}): {detail}")
        if response.status_code >= 400:
            raise LLMProviderError(
                f"Ollama API error ({response.status_code}): {self._error_detail(response)}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMInvalidResponse("Ollama returned a non-JSON response") from exc

        try:
            message = payload["message"]
            text = message.get("content") or ""
        except (KeyError, TypeError) as exc:
            raise LLMInvalidResponse(f"Ollama returned no message: {payload!r}") from exc

        keys = ("model", "created_at", "done", "total_duration", "load_duration")
        raw = {k: payload.get(k) for k in keys if k in payload}
        if message.get("tool_calls"):
            raw["tool_calls"] = message["tool_calls"]

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self._model,
            raw=raw or None,
            usage=_normalize_usage(payload),
        )

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            return str(response.json().get("error", response.text))[:300]
        except ValueError:
            return response.text[:300]

    def close(self) -> None:
        self._client.close()


def _normalize_usage(payload: dict[str, Any]) -> dict[str, Any] | None:
    keys = ("prompt_eval_count", "eval_count", "eval_duration")
    present = {k: payload.get(k) for k in keys if payload.get(k) is not None}
    return present or None
