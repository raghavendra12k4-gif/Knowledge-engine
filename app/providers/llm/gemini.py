"""Gemini REST adapter for the LLM provider interface.

Talks to the Gemini ``generateContent`` endpoint directly with ``httpx`` so the
application does not depend on the ``google-genai`` client package.  System
messages are mapped to the Gemini ``systemInstruction`` field and structured
output is requested through ``responseMimeType: application/json`` plus an
optional ``responseSchema``.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
from typing import Any

import httpx

from app.core.config import settings
from app.providers.llm.base import (
    LLMInvalidResponse,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    _normalize_messages,
)

logger = logging.getLogger(__name__)

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

_ROLE_MAP = {"user": "user", "assistant": "model", "tool": "function", "system": "system"}


class GeminiProvider(LLMProvider):
    """Gemini (Google Generative Language) REST adapter."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ):
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key or self.api_key == "your_api_key_here":
            raise LLMUnavailableError("GEMINI_API_KEY is required for the Gemini provider")
        self.model = model or settings.llm_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._client = httpx.Client(timeout=self.timeout_seconds)

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        self._model = value

    def _url(self) -> str:
        encoded = urllib.parse.quote(self._model, safe="")
        key = urllib.parse.quote(self.api_key, safe="")
        return f"{_BASE_URL}/{encoded}:generateContent?key={key}"

    @staticmethod
    def _build_parts(messages: list[LLMMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        system_text: str | None = None
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = _ROLE_MAP.get(message.role, message.role)
            if role == "system":
                system_text = (
                    (system_text + "\n" + message.content) if system_text else message.content
                )
                continue
            contents.append({"role": role, "parts": [{"text": message.content}]})
        return system_text, contents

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
        system_text, contents = self._build_parts(norm)

        generation_config: dict[str, Any] = {"temperature": 0.2}
        if schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = schema

        body: dict[str, Any] = {"contents": contents, "generationConfig": generation_config}
        if system_text:
            body["systemInstruction"] = {"role": "system", "parts": [{"text": system_text}]}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]

        try:
            response = self._client.post(self._url(), json=body)
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"Gemini request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Gemini request failed: {exc}") from exc

        if response.status_code == 429:
            raise LLMRateLimitError(f"Gemini rate limit exceeded: {response.text[:200]}")
        if response.status_code >= 400:
            detail = self._error_detail(response)
            raise LLMProviderError(f"Gemini API error ({response.status_code}): {detail}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMInvalidResponse("Gemini returned a non-JSON response") from exc

        try:
            candidates = payload["candidates"]
            first = candidates[0]
            parts = first["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if "text" in part)
            if not text and "functionCall" in first.get("content", {}).get("parts", [{}])[0]:
                call = first["content"]["parts"][0]["functionCall"]
                text = json.dumps(call)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMInvalidResponse(f"Gemini returned no usable text: {payload!r}") from exc

        usage = payload.get("usageMetadata")
        raw = {
            "candidates": candidates,
            "usageMetadata": usage,
        }
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self._model,
            raw=raw,
            usage=_normalize_usage(usage),
        )

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            error = response.json().get("error", {})
            return str(error.get("message") or error)[:300]
        except ValueError:
            return response.text[:300]

    def close(self) -> None:
        self._client.close()


def _normalize_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not usage:
        return None
    return {
        "prompt_tokens": usage.get("promptTokenCount"),
        "completion_tokens": usage.get("candidatesTokenCount"),
        "total_tokens": usage.get("totalTokenCount"),
    }
