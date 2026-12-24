"""LLM provider interface.

Providers turn a list of chat messages into a text (optionally structured)
response behind one common contract:

    LLM.generate(messages, system=None, schema=None, tools=None) -> LLMResponse

Concrete providers live in this package and are selected through
:func:`app.providers.llm.factory.get_llm_provider` so the rest of the
application never imports Gemini or Ollama directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMMessage:
    """One chat message."""

    role: str
    """Role of the message author (system, user, assistant, tool)."""

    content: str
    """Message text."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM output, independent of the underlying provider."""

    text: str
    """Model output text.  When *schema* was requested this is a JSON string."""

    provider: str
    """Provider name (e.g. ``"gemini"`` or ``"ollama"``)."""

    model: str
    """Model identifier used for the request."""

    raw: dict[str, Any] | None = None
    """Provider-specific response body (for tool calls, telemetry, etc.)."""

    usage: dict[str, Any] | None = None
    """Token usage when reported by the provider."""


class LLMProviderError(Exception):
    """Base error for all LLM provider failures."""


class LLMRateLimitError(LLMProviderError):
    """The provider rate-limited the request; callers may back off and retry."""


class LLMUnavailableError(LLMProviderError):
    """The provider is unreachable or the requested model is unavailable."""


class LLMInvalidResponse(LLMProviderError):
    """The provider returned a response the adapter could not interpret."""


Messages = list[LLMMessage] | list[dict[str, str]]


def _normalize_messages(messages: Messages) -> list[LLMMessage]:
    """Coerce dict-shaped messages into :class:`LLMMessage` instances."""
    normalized: list[LLMMessage] = []
    for message in messages:
        if isinstance(message, LLMMessage):
            normalized.append(message)
        else:
            normalized.append(
                LLMMessage(
                    role=str(message.get("role", "user")),
                    content=str(message.get("content", "")),
                )
            )
    return normalized


class LLMProvider(ABC):
    """Abstract LLM provider.  Concrete providers handle a single generate call."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name (used for caching / telemetry)."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier used by this provider instance."""

    @abstractmethod
    def generate(
        self,
        messages: Messages,
        *,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Generate a completion for *messages*.

        *system* is an optional system prompt.  Providers that support a native
        system slot expose it separately (Gemini ``systemInstruction``,
        Ollama ``role: system``); implementations may also fold it into
        *messages*.
        *schema* is a JSON Schema dict requesting structured JSON output.
        *tools* is a list of tool/function declarations the model may call.

        Raises :class:`LLMProviderError` (or a subclass) on failure so callers
        never see provider-specific exceptions.
        """
        raise NotImplementedError
