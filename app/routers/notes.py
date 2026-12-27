import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.db import get_db
from app.services import notes as notes_service

router = APIRouter(tags=["notes"])


class CreateNoteRequest(BaseModel):
    title: str | None = None
    content: str = ""
    tags: list[str] = Field(default_factory=list)


class UpdateNoteRequest(BaseModel):
    content: str | None = None
    title: str | None = None
    tags: list[str] | None = None


class DailyNoteRequest(BaseModel):
    date: str | None = None


def _get_or_404(conn: sqlite3.Connection, note_id: int) -> dict:
    payload = notes_service.get_note(conn, note_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="note not found")
    return payload


@router.get("/notes")
def list_notes_route(
    q: str | None = Query(None, description="Search note titles/content"),
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
    conn: sqlite3.Connection = Depends(get_db),
):
    return {"notes": notes_service.list_notes(conn, query=q, limit=limit, offset=offset)}


@router.post("/notes")
def create_note_route(
    body: CreateNoteRequest,
    conn: sqlite3.Connection = Depends(get_db),
):
    return notes_service.create_note(
        conn,
        title=body.title,
        content=body.content,
        tags=body.tags,
    )


# Declared before /notes/{note_id} so "daily" and "suggest" are not parsed as ids.
@router.get("/notes/suggest")
def suggest_notes_route(
    q: str = Query("", description="Title prefix/substring"),
    limit: int = Query(20, ge=1, le=50),
    conn: sqlite3.Connection = Depends(get_db),
):
    return {"notes": notes_service.suggest_notes(conn, q, limit=limit)}


@router.post("/notes/daily")
def daily_note_route(
    body: DailyNoteRequest | None = None,
    conn: sqlite3.Connection = Depends(get_db),
):
    try:
        day = notes_service.parse_daily_date(body.date if body is not None else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = notes_service.get_or_create_daily_note(conn, day)
    if payload is None:
        raise HTTPException(status_code=500, detail="could not create daily note")
    return payload


@router.get("/notes/{note_id}")
def get_note_route(
    note_id: int,
    conn: sqlite3.Connection = Depends(get_db),
):
    return _get_or_404(conn, note_id)


@router.patch("/notes/{note_id}")
def update_note_route(
    note_id: int,
    body: UpdateNoteRequest,
    conn: sqlite3.Connection = Depends(get_db),
):
    if body.content is None and body.title is None and body.tags is None:
        raise HTTPException(
            status_code=422, detail="provide content, title, or tags"
        )
    payload = notes_service.update_note(
        conn,
        note_id,
        content=body.content,
        title=body.title,
        tags=body.tags,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="note not found")
    return payload


@router.delete("/notes/{note_id}")
def delete_note_route(
    note_id: int,
    conn: sqlite3.Connection = Depends(get_db),
):
    if not notes_service.delete_note(conn, note_id):
        raise HTTPException(status_code=404, detail="note not found")
    return {"deleted": True, "id": note_id}


@router.get("/notes/{note_id}/backlinks")
def backlinks_route(
    note_id: int,
    conn: sqlite3.Connection = Depends(get_db),
):
    payload = _get_or_404(conn, note_id)
    return {
        "note_id": note_id,
        "backlinks": payload["backlinks"],
        "count": payload["backlink_count"],
    }