"""Conversation API for follow-up questions.

GET    /api/conversations        list conversations (most recently active first)
GET    /api/conversations/{id}   get a conversation with its messages
POST   /api/conversations        create a conversation (optional ?title=)
DELETE /api/conversations/{id}   delete a conversation and its messages
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.db import get_db
from app.services import conversations as conversation_service

router = APIRouter()


@router.get("/conversations")
def list_conversations_route(
    db: sqlite3.Connection = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """List conversations ordered by most recently updated first."""
    return {
        "conversations": conversation_service.list_conversations(
            db, limit=limit, offset=offset
        ),
    }


@router.get("/conversations/{conversation_id}")
def get_conversation_route(
    conversation_id: int,
    db: sqlite3.Connection = Depends(get_db),
):
    """Get a single conversation with its messages in chronological order."""
    conv = conversation_service.get_conversation(db, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    messages = conversation_service.get_messages(db, conversation_id)
    return {"conversation": conv, "messages": messages}


@router.post("/conversations")
def create_conversation_route(
    title: str | None = Query(None),
    db: sqlite3.Connection = Depends(get_db),
):
    """Create a new conversation."""
    return conversation_service.create_conversation(db, title=title)


@router.delete("/conversations/{conversation_id}")
def delete_conversation_route(
    conversation_id: int,
    db: sqlite3.Connection = Depends(get_db),
):
    """Delete a conversation and all of its messages."""
    ok = conversation_service.delete_conversation(db, conversation_id)
    if not ok:
        raise HTTPException(status_code=404, detail="conversation not found")
    return {"deleted": True, "id": conversation_id}
