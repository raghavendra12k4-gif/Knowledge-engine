"""Ask API: the full RAG turn streamed over Server-Sent Events (A5.6 / A5.7).

POST /api/ask   { question, conversation_id? }  -> text/event-stream
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Body, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.db import get_db
from app.services import ask as ask_service

router = APIRouter(tags=["ask"])


class AskRequest(BaseModel):
    question: str
    conversation_id: int | None = None


@router.post("/ask")
def ask_route(
    body: AskRequest = Body(...),
    conn: sqlite3.Connection = Depends(get_db),
):
    """Ask a question and stream the answer as Server-Sent Events.

    Events: ``started`` → ``retrieval`` → ``sources`` → [``token`` deltas] →
    ``verification`` → ``completed``.  On abstention: ``started`` →
    ``retrieval`` → ``sources`` → ``abstained`` → ``completed``.  On failure:
    ``error`` → ``completed``.
    """
    return StreamingResponse(
        ask_service.stream_ask(conn, body.conversation_id, body.question),
        media_type="text/event-stream",
    )
