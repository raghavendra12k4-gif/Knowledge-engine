"""Prompt registry base types.

A :class:`Prompt` bundles a versioned id, system instructions, a prompt-building
function, and an optional Pydantic response model.  ``ref`` renders the
versioned identifier (e.g. ``rag.answer@1``) that is stored with every answer so
prompts can be compared and changed safely later.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


class PromptNotFoundError(KeyError):
    """Raised when a prompt reference cannot be resolved."""


@dataclass(frozen=True)
class Prompt:
    """A single versioned prompt."""

    id: str
    version: int
    system: str
    build: Callable[..., str]
    response_model: type[BaseModel] | None = None

    @property
    def ref(self) -> str:
        """Versioned identifier, e.g. ``rag.answer@1``."""
        return f"{self.id}@{self.version}"

    @property
    def json_schema(self) -> dict[str, Any] | None:
        """JSON Schema for structured output (None when no response model)."""
        if self.response_model is None:
            return None
        return self.response_model.model_json_schema()

    def build_prompt(self, **kwargs: Any) -> str:
        """Build the user/context portion of the prompt."""
        return self.build(**kwargs)
