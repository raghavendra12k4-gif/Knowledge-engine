"""Prompt registry: resolve versioned prompt references to prompt objects.

Supported references:
  * ``rag.answer`` / ``rag.answer@latest`` — newest version
  * ``rag.answer@1`` — exact version
"""

from __future__ import annotations

from app.prompts.base import Prompt, PromptNotFoundError
from app.prompts.rag.answer_v1 import ANSWER_V1
from app.prompts.rag.rewrite_v1 import REWRITE_V1

PROMPTS: dict[str, Prompt] = {
    ANSWER_V1.id: ANSWER_V1,
    REWRITE_V1.id: REWRITE_V1,
}


def get_prompt(ref: str) -> Prompt:
    """Resolve a prompt reference (``rag.answer@1``, ``rag.answer``, or ``@latest``)."""
    pid, _, ver = ref.rpartition("@")
    if not pid:  # no "@" present
        pid, ver = ref, "latest"
    prompt = PROMPTS.get(pid)
    if prompt is None:
        raise PromptNotFoundError(
            f"unknown prompt id '{pid}' (available: {', '.join(sorted(PROMPTS))})"
        )
    if ver in ("", "latest"):
        return prompt
    if ver.isdigit() and int(ver) == prompt.version:
        return prompt
    raise PromptNotFoundError(
        f"prompt '{pid}@{ver}' not found (available: {prompt.ref})"
    )


__all__: list[str] = ["PROMPTS", "get_prompt", "Prompt", "PromptNotFoundError"]
