"""Structured table retrieval: exact row-label + column-header cell lookup.

Deterministic matching first: tokenize the query, match row labels and column
headers across all persisted tables, then intersect to find the exact cell.
Returns cell values, locators, and flags ambiguous or missing results.  Falls
back to fuzzy token-overlap scoring when no exact match exists.

No LLM is used here; the caller decides whether to invoke one for genuinely
ambiguous natural-language questions.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from app.services.tables import _STOPWORDS

_TOKEN_RE_LOCAL = re.compile(r"\w+", flags=re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE_LOCAL.findall(text or "")
        if t.lower() not in _STOPWORDS and len(t) > 1
    }


@dataclass
class CellMatch:
    """One resolved cell match."""

    table_id: int
    document_id: int
    document_title: str
    page_number: int | None
    table_index: int
    row_index: int
    column_index: int
    value: str
    row_label: str | None
    column_header: str | None
    score: float
    locator: dict[str, Any] = field(default_factory=dict)
    table_title: str | None = None


@dataclass
class TableRetrievalResult:
    """Outcome of structured table retrieval for one query."""

    matches: list[CellMatch] = field(default_factory=list)
    ambiguous: bool = False
    missing: list[str] = field(default_factory=list)
    reason: str = ""
    searched_tables: int = 0
    ambiguity_type: str = ""

    @property
    def has_exact(self) -> bool:
        return any(m.score >= 1.0 for m in self.matches)

    @property
    def best(self) -> CellMatch | None:
        if not self.matches:
            return None
        return max(self.matches, key=lambda m: m.score)


def _table_locator(table: dict) -> dict[str, Any]:
    loc = table.get("locator") or {}
    if isinstance(loc, str):
        import json

        try:
            loc = json.loads(loc)
        except Exception:
            loc = {}
    return dict(loc)


def retrieve_cells(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 10,
    document_id: int | None = None,
) -> TableRetrievalResult:
    """Find table cells matching *query* by row label / column header.

    Strategy:

    1. Load all tables (optionally filtered by document).
    2. For each table, collect distinct row labels and column headers.
    3. Tokenize the query; match tokens against row labels and column headers
       (exact, then substring).
    4. For each table where at least one row-label token and one column-header
       token match, intersect to find candidate cells.
    5. Score by token overlap; return the best non-ambiguous matches.

    Returns empty matches (not an error) when no table cell matches.
    """
    qtokens = _tokens(query)
    if not qtokens:
        return TableRetrievalResult(
            matches=[], reason="no meaningful tokens in query", searched_tables=0
        )

    rows = conn.execute(
        """
        SELECT DISTINCT dt.id AS table_id, dt.document_id, d.title AS document_title,
               dt.title AS table_title, dt.page_number, dt.table_index, dt.locator
        FROM document_tables dt
        JOIN documents d ON d.id = dt.document_id
        WHERE 1=1
        """
        + (" AND dt.document_id = ?" if document_id is not None else ""),
        ([document_id] if document_id is not None else []),
    ).fetchall()

    result = TableRetrievalResult(searched_tables=len(rows))

    for row in rows:
        table_id = int(row["table_id"])
        cells = conn.execute(
            """
            SELECT row_index, column_index, row_label, column_header, value,
                          is_header, header_level, row_span, col_span, bbox
            FROM table_cells WHERE table_id = ?
            ORDER BY row_index, column_index
            """,
            (table_id,),
        ).fetchall()
        if not cells:
            continue

        # Distinct row labels (non-header rows) and column headers (all cells).
        # Map lowercased key -> (original value, matching cells) to preserve case.
        row_labels: dict[str, tuple[str, list[sqlite3.Row]]] = {}
        col_headers: dict[str, tuple[str, list[sqlite3.Row]]] = {}
        for cell in cells:
            rl = cell["row_label"]
            ch = cell["column_header"]
            if rl and not cell["is_header"]:
                key = rl.lower()
                if key not in row_labels:
                    row_labels[key] = (rl, [])
                row_labels[key][1].append(cell)
            if ch:
                key = ch.lower()
                if key not in col_headers:
                    col_headers[key] = (ch, [])
                col_headers[key][1].append(cell)

        # Match query tokens against row labels and column headers.
        matched_row_labels: dict[str, tuple[str, list[sqlite3.Row]]] = {}
        matched_col_headers: dict[str, tuple[str, list[sqlite3.Row]]] = {}
        for label_key, (label_orig, cell_list) in row_labels.items():
            label_tokens = _tokens(label_orig)
            if label_tokens and label_tokens & qtokens:
                matched_row_labels[label_key] = (label_orig, cell_list)
            elif any(re.search(r"\b" + re.escape(qt) + r"\b", label_orig.lower()) for qt in qtokens):
                matched_row_labels[label_key] = (label_orig, cell_list)
        for header_key, (header_orig, cell_list) in col_headers.items():
            header_tokens = _tokens(header_orig)
            if header_tokens and header_tokens & qtokens:
                matched_col_headers[header_key] = (header_orig, cell_list)
            elif any(re.search(r"\b" + re.escape(qt) + r"\b", header_orig.lower()) for qt in qtokens):
                matched_col_headers[header_key] = (header_orig, cell_list)

        if not matched_row_labels or not matched_col_headers:
            continue

        # Row context: all values in each row, to help match tokens like
        # "North" that appear in a sibling cell of the target row.
        row_context: dict[int, str] = {}
        for cell in cells:
            row_context.setdefault(int(cell["row_index"]), [])
            row_context[int(cell["row_index"])].append(cell["value"] or "")
        row_context = {r: " ".join(v) for r, v in row_context.items()}

        # Intersect: find cells at (matched row, matched column).
        for rlabel_key, (rlabel_orig, rcells) in matched_row_labels.items():
            for cheader_key, (cheader_orig, ccells) in matched_col_headers.items():
                # Cells sharing both a row label and a column header.
                row_indices = {c["row_index"] for c in rcells}
                col_indices = {c["column_index"] for c in ccells}
                for cell in cells:
                    if (
                        cell["row_index"] in row_indices
                        and cell["column_index"] in col_indices
                        and not cell["is_header"]
                    ):
                        score = _score_cell(
                            qtokens,
                            rlabel_orig,
                            cheader_orig,
                            cell["value"],
                            row_context.get(int(cell["row_index"]), ""),
                        )
                        result.matches.append(
                            CellMatch(
                                table_id=table_id,
                                document_id=int(row["document_id"]),
                                document_title=row["document_title"] or "",
                                table_title=row["table_title"] or None,
                                page_number=row["page_number"],
                                table_index=int(row["table_index"]),
                                row_index=int(cell["row_index"]),
                                column_index=int(cell["column_index"]),
                                value=cell["value"],
                                row_label=rlabel_orig,
                                column_header=cheader_orig,
                                score=score,
                                locator={
                                    **_table_locator(dict(row)),
                                    "table_id": table_id,
                                    "row_index": int(cell["row_index"]),
                                    "column_index": int(cell["column_index"]),
                                    "bbox": cell["bbox"],
                                },
                            )
                        )

    if not result.matches:
        result.missing = [query]
        result.reason = "no row-label / column-header match found"
        return result

    # Deduplicate by (table_id, row_index, column_index), keeping best score.
    best_by_key: dict[tuple[int, int, int], CellMatch] = {}
    for m in result.matches:
        key = (m.table_id, m.row_index, m.column_index)
        if key not in best_by_key or m.score > best_by_key[key].score:
            best_by_key[key] = m
    result.matches = sorted(
        best_by_key.values(), key=lambda m: -m.score
    )[:limit]

    # Ambiguity is meaningful only among near-top candidates.  Multiple
    # candidates are not ambiguous when the query explicitly asks for several
    # different row labels or several different columns.
    top_score = result.matches[0].score if result.matches else 0.0
    near_top = [m for m in result.matches if m.score >= top_score * 0.9 and top_score > 0]
    distinct_tables = {m.table_id for m in near_top}
    distinct_row_labels = {
        (m.row_label or "").strip().lower()
        for m in near_top
        if m.row_label
    }
    distinct_column_headers = {
        (m.column_header or "").strip().lower()
        for m in near_top
        if m.column_header
    }
    explicit_multiple_values = (
        len(distinct_row_labels) > 1 or len(distinct_column_headers) > 1
    )

    duplicate_intents: dict[tuple[int, str, str], int] = {}
    for match in near_top:
        intent = (
            match.table_id,
            (match.row_label or "").strip().lower(),
            (match.column_header or "").strip().lower(),
        )
        duplicate_intents[intent] = duplicate_intents.get(intent, 0) + 1
    duplicate_row_column_intent = any(count > 1 for count in duplicate_intents.values())

    if duplicate_row_column_intent:
        result.ambiguous = True
        result.ambiguity_type = "duplicate_row_column"
        result.reason = "multiple table cells satisfy the same row-label / column-header intent"
    elif len(distinct_tables) > 1 and not explicit_multiple_values:
        result.ambiguous = True
        result.ambiguity_type = "multiple_tables"
        result.reason = "near-top table cells occur in multiple tables"
    elif len(near_top) > 1 and len({(m.row_index, m.column_index) for m in near_top}) > 1:
        # A single table can still contain duplicate row labels.  If the query
        # did not request multiple distinct axes, retain the ambiguity.
        result.ambiguous = not explicit_multiple_values
        if result.ambiguous:
            result.ambiguity_type = "multiple_cells"
            result.reason = "multiple near-top cells match the same table query"

    return result


def _score_cell(
    qtokens: set[str], row_label: str, col_header: str, value: str,
    row_context: str = "",
) -> float:
    """Score a candidate cell 0.0-1.0 by query-token overlap."""
    field_tokens = _tokens(row_label or "") | _tokens(col_header or "") | _tokens(
        value or ""
    ) | _tokens(row_context)
    if not field_tokens:
        return 0.0
    overlap = len(qtokens & field_tokens)
    return overlap / len(qtokens)


def get_cell_value(
    conn: sqlite3.Connection,
    table_id: int,
    row_index: int,
    column_index: int,
) -> str | None:
    """Return the exact value of one cell, or None."""
    row = conn.execute(
        """SELECT value FROM table_cells
           WHERE table_id = ? AND row_index = ? AND column_index = ?""",
        (table_id, row_index, column_index),
    ).fetchone()
    return row["value"] if row else None
