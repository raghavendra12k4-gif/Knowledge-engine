"""Versioned prompts and structured response schemas."""

from app.prompts.base import Prompt, PromptNotFoundError
from app.prompts.registry import PROMPTS, get_prompt
from app.prompts.schemas import (
    AnswerResponse,
    Claim,
    RewriteResponse,
    SchemaValidationError,
    build_answer_payload,
    parse_answer_response,
    parse_rewrite_response,
)

__all__ = [
    "PROMPTS",
    "Prompt",
    "PromptNotFoundError",
    "get_prompt",
    "AnswerResponse",
    "Claim",
    "RewriteResponse",
    "SchemaValidationError",
    "parse_answer_response",
    "parse_rewrite_response",
    "build_answer_payload",
]
