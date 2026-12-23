"""Pydantic response schemas for the LLM.

These define the exact shape the model must return and are used both for
structured-output requests (via the provider ``schema`` argument) and for
validating raw model text before it reaches the application.  Malformed
responses raise :class:`SchemaValidationError` instead of being parsed
manually.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator


class SchemaValidationError(ValueError):
    """Raised when a raw model response does not match the expected schema."""


class Claim(BaseModel):
    """One factual statement and the source ids that support it."""

    model_config = {"extra": "forbid"}

    text: str = Field(min_length=1, description="A factual statement.")
    source_ids: list[str] = Field(
        default_factory=list, description="Source ids (e.g. S1, S2) supporting this claim."
    )
    quote: str | None = Field(
        default=None,
        description="Optional short verbatim quote from a cited source that supports the claim.",
    )

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("claim text must not be blank")
        return value


class AnswerResponse(BaseModel):
    """Structured RAG answer (see ``rag.answer@1``)."""

    model_config = {"extra": "forbid"}

    answer_markdown: str = Field(description="The answer explanation in markdown.")
    claims: list[Claim] = Field(description="Atomic factual claims with their sources.")
    missing_info: str = Field(
        description="What information is missing; empty string if nothing is missing."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence between 0 and 1.")


class RewriteResponse(BaseModel):
    """Standalone query produced by ``rag.rewrite@1``."""

    model_config = {"extra": "forbid"}

    query: str = Field(min_length=1, description="A self-contained search query.")

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


def parse_answer_response(
    raw: str,
    *,
    valid_source_ids: set[str] | None = None,
) -> AnswerResponse:
    """Parse and validate a raw model response into an :class:`AnswerResponse`.

    Raises :class:`SchemaValidationError` on invalid JSON, schema violations,
    or (when *valid_source_ids* is provided) any claim citing an unknown source.
    """
    if not isinstance(raw, str):
        raise SchemaValidationError("response is not a string")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"response is not valid JSON: {exc}") from exc
    try:
        response = AnswerResponse.model_validate(data)
    except ValidationError as exc:
        raise SchemaValidationError(f"response failed schema validation: {exc}") from exc
    if valid_source_ids is not None:
        invalid = sorted(
            {
                sid
                for claim in response.claims
                for sid in claim.source_ids
                if sid not in valid_source_ids
            }
        )
        if invalid:
            raise SchemaValidationError(f"response cites unknown source ids: {invalid}")
    return response


def build_answer_payload(response: AnswerResponse, prompt_ref: str) -> dict[str, Any]:
    """Wrap a validated answer with its prompt version for storage/telemetry.

    Returns a JSON-friendly dict such as ``{"prompt_ref": "rag.answer@1",
    "answer": {...}}`` so the prompt version is recorded alongside the answer.
    """
    return {"prompt_ref": prompt_ref, "answer": response.model_dump()}


def parse_rewrite_response(raw: str) -> RewriteResponse:
    """Parse and validate a raw query-rewrite response into a :class:`RewriteResponse`."""
    if not isinstance(raw, str):
        raise SchemaValidationError("rewrite response is not a string")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"rewrite response is not valid JSON: {exc}") from exc
    try:
        return RewriteResponse.model_validate(data)
    except ValidationError as exc:
        raise SchemaValidationError(f"rewrite response failed schema validation: {exc}") from exc
