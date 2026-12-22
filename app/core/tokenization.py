"""Embedding-model tokenizer access for A2 chunk sizing.

The real embedding tokenizer (``transformers.AutoTokenizer``) is used when
available.  When the dependency or model is not installed, we fall back to a
cheap word-ish approximation so the rest of the pipeline stays runnable in any
environment.
"""

from __future__ import annotations

import logging
import math
import re
from functools import lru_cache

from app.core.config import settings

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\S+")


def _estimate_tokens_fallback(text: str) -> int:
    """Cheap word-ish + punctuation-density approximation (A2 placeholder)."""
    words = len(_WORD_RE.findall(text))
    chars = len(text)
    return max(1, int(math.ceil(max(words * 1.3, chars / 4.2))))


@lru_cache(maxsize=1)
def get_embedding_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The embedding tokenizer dependency is not installed"
        ) from exc

    try:
        return AutoTokenizer.from_pretrained(settings.embedding_model_name)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load embedding tokenizer '{settings.embedding_model_name}'"
        ) from exc


def count_embedding_tokens(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    try:
        tokenizer = get_embedding_tokenizer()
        return len(tokenizer.encode(text, add_special_tokens=True))
    except Exception as exc:  # noqa: BLE001 - degrade to approximation
        logger.warning(
            "Embedding tokenizer unavailable (%s); falling back to approximation", exc
        )
        return _estimate_tokens_fallback(text)
