import sqlite3
from typing import Literal

from fastapi import APIRouter, Body, Depends, Query
from pydantic import BaseModel

from app.core.db import get_db
from app.core.jobs import create_job
from app.services.search import search

router = APIRouter(tags=["search"])

SearchMode = Literal["hybrid", "keyword", "semantic"]


class EmbeddingRebuildRequest(BaseModel):
    full: bool = False


@router.get("/search")
def search_route(
    q: str = Query("", description="Search query"),
    mode: SearchMode = "hybrid",
    limit: int = Query(10, ge=1, le=50),
    type_: str | None = Query(None, alias="type", description="Document kind filter"),
    tag: str | None = Query(None, description="Tag filter"),
    date: str | None = Query(None, description="Created date (YYYY-MM-DD)"),
    conn: sqlite3.Connection = Depends(get_db),
):
    return search(
        conn,
        q,
        mode=mode,
        limit=limit,
        kind=type_,
        tag=tag,
        date=date,
    )


@router.post("/embeddings/rebuild")
def rebuild_embeddings(
    body: EmbeddingRebuildRequest | None = Body(default=None),
    conn: sqlite3.Connection = Depends(get_db),
):
    job_id = create_job(
        conn,
        type="embed_rebuild",
        payload={"full": bool(body.full) if body is not None else False},
    )
    return {"job_id": job_id, "status": "queued"}