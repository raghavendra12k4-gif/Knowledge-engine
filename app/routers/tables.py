import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.db import get_db
from app.services.tables import (
    get_table,
    get_table_by_id,
    list_tables_for_document,
    search_table_cells,
)

router = APIRouter(tags=["tables"])


@router.get("/documents/{document_id}/tables")
def list_tables(document_id: int, conn: sqlite3.Connection = Depends(get_db)):
    return {
        "document_id": document_id,
        "tables": list_tables_for_document(conn, document_id),
    }


@router.get("/documents/{document_id}/tables/{table_id}")
def get_document_table(document_id: int, table_id: int, conn: sqlite3.Connection = Depends(get_db)):
    table = get_table(conn, document_id, table_id)
    if table is None:
        raise HTTPException(status_code=404, detail="table not found")
    return table


@router.get("/tables/search")
def search_tables(
    q: str = Query(..., min_length=1, description="Text to find in table cells"),
    limit: int = Query(20, ge=1, le=200),
    conn: sqlite3.Connection = Depends(get_db),
):
    return {
        "query": q,
        "limit": limit,
        "matches": search_table_cells(conn, q, limit=limit),
    }


@router.get("/tables/{table_id}")
def get_table_route(table_id: int, conn: sqlite3.Connection = Depends(get_db)):
    table = get_table_by_id(conn, table_id)
    if table is None:
        raise HTTPException(status_code=404, detail="table not found")
    return table


@router.get("/tables/{table_id}/cells")
def list_cells(table_id: int, conn: sqlite3.Connection = Depends(get_db)):
    table = get_table_by_id(conn, table_id)
    if table is None:
        raise HTTPException(status_code=404, detail="table not found")
    return {"table_id": table_id, "cells": table["cells"]}
