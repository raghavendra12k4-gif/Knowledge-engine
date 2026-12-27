"""Sidecar storage for simple PDF comments (text annotations).

Comments never modify the original PDF; they are stored as JSON next to the
data directory so originals stay immutable and re-ingesting the PDF keeps
working.  The viewer overlays them on the rendered page images.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import settings


def _path(document_id: int) -> Path:
    return settings.comments_dir / f"{document_id}.json"


def list_comments(document_id: int) -> list[dict]:
    path = _path(document_id)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def add_comment(
    document_id: int, *, page: int, text: str, x: float = 60, y: float = 60
) -> dict:
    comments = list_comments(document_id)
    comment = {
        "id": len(comments) + 1,
        "page": int(page),
        "text": text,
        "x": float(x),
        "y": float(y),
    }
    comments.append(comment)
    path = _path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comments, indent=2), encoding="utf-8")
    return comment


def clear_comments(document_id: int) -> None:
    _path(document_id).unlink(missing_ok=True)