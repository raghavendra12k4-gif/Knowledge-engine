"""The query-rewrite prompt (``rag.rewrite@1``).

Rewrites a follow-up question into a standalone search query so it can be
retrieved without conversation context.
"""

from __future__ import annotations

from app.prompts.base import Prompt
from app.prompts.schemas import RewriteResponse

SYSTEM = (
    "You rewrite a follow-up question into a single self-contained search query that "
    "includes the necessary context from the conversation. Do not answer the question. "
    "Return only the rewritten query in the structured response."
)


def build_rewrite(query: str, *, history: str | None = None) -> str:
    """Build the user prompt for rewriting a follow-up query."""
    parts: list[str] = []
    if history:
        parts.append(f"Conversation history:\n{history}")
    parts.append(f"Follow-up question:\n{query}")
    parts.append("Rewrite the follow-up into one self-contained search query.")
    return "\n\n".join(parts)


REWRITE_V1 = Prompt(
    id="rag.rewrite",
    version=1,
    system=SYSTEM,
    build=build_rewrite,
    response_model=RewriteResponse,
)
