"""Structured table model, persistence, and independent cell queries.

Extraction produces :class:`Table` objects made of logical cells.  A cell may
span multiple rows/columns (merged cells); spans are stored on the cell rather
than duplicating the value, and :meth:`Table.expanded_rows` materialises a
regular grid for display/export.

Tables are kept in their own tables alongside the existing chunks.  Chunks
remain the semantic-search unit; ``document_tables`` / ``table_cells`` make
cell values independently queryable and let callers address a specific cell.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "this",
    "that",
    "these",
    "those",
    "can",
    "may",
    "might",
    "do",
    "does",
    "did",
    "what",
    "how",
    "why",
    "when",
    "where",
    "which",
    "who",
    "me",
    "my",
    "i",
    "you",
    "about",
    "explain",
    "tell",
    "please",
}


def clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip().replace("Class -", "Class")


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class TableCell:
    value: str
    row_index: int
    column_index: int
    row_label: str | None = None
    column_header: str | None = None
    is_header: bool = False
    header_level: int = 0
    row_span: int = 1
    col_span: int = 1
    bbox: str | None = None

    def to_dict(self) -> dict:
        return {
            "row_index": self.row_index,
            "column_index": self.column_index,
            "value": self.value,
            "row_label": self.row_label,
            "column_header": self.column_header,
            "is_header": self.is_header,
            "header_level": self.header_level,
            "row_span": self.row_span,
            "col_span": self.col_span,
            "bbox": self.bbox,
        }


@dataclass
class Table:
    cells: list[TableCell] = field(default_factory=list)
    page_number: int | None = None
    table_index: int = 0
    title: str | None = None
    locator: dict = field(default_factory=dict)
    header_rows: int = 1
    id: int | None = None
    document_id: int | None = None
    warnings: list[str] = field(default_factory=list)
    flagged: bool = False
    raw_rows: list[list[str]] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return max((c.row_index + c.row_span for c in self.cells), default=0)

    @property
    def column_count(self) -> int:
        return max((c.column_index + c.col_span for c in self.cells), default=0)

    @property
    def header(self) -> list[str]:
        """Values from the first header row, by column index."""
        if not self.cells:
            return []
        width = self.column_count
        row = [""] * width
        for cell in self.cells:
            if cell.row_index == 0:
                for offset in range(cell.col_span):
                    col = cell.column_index + offset
                    if col < width:
                        row[col] = cell.value
        return row

    def expanded_rows(self) -> list[list[str]]:
        """Return a regular grid, repeating merged values in covered cells."""
        if not self.cells:
            return []
        rows: list[list[str]] = [[""] * self.column_count for _ in range(self.row_count)]
        for cell in self.cells:
            for dr in range(cell.row_span):
                for dc in range(cell.col_span):
                    r = cell.row_index + dr
                    c = cell.column_index + dc
                    if 0 <= r < self.row_count and 0 <= c < self.column_count:
                        rows[r][c] = cell.value
        return rows

    def _column_headers(self, grid: list[list[str]]) -> list[str]:
        if not grid:
            return []
        header_rows = max(1, min(self.header_rows, len(grid)))
        headers: list[str] = []
        for col in range(len(grid[0])):
            parts = [grid[row][col] for row in range(header_rows) if grid[row][col]]
            headers.append(" > ".join(parts))
        return headers

    def to_markdown(self) -> str:
        if not self.cells:
            return ""
        grid = self.expanded_rows()
        if not grid:
            return ""
        header_rows = max(0, min(self.header_rows, len(grid)))
        lines = [" | ".join(row) for row in grid[:header_rows]]
        if header_rows:
            lines.append(" | ".join(["---"] * len(grid[0])))
        lines.extend(" | ".join(row) for row in grid[header_rows:])

        headers = self._column_headers(grid)
        mappings: list[str] = []
        for row in grid[header_rows:]:
            row_label = row[0] if row else ""
            pairs = [f"{header or cell}: {cell}" for header, cell in zip(headers, row)]
            if pairs:
                if row_label and len(pairs) > 1:
                    mappings.append(f"{row_label} — " + "; ".join(pairs[1:]))
                else:
                    mappings.append("; ".join(pairs))
        text = "\n".join(lines)
        if mappings:
            text += "\n\n" + "\n".join(mappings)
        return text

    def to_dict(self, *, include_cells: bool = True, include_rows: bool = True) -> dict:
        data = {
            "id": self.id,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "table_index": self.table_index,
            "title": self.title,
            "locator": self.locator,
            "header_rows": self.header_rows,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "raw_rows": self.raw_rows,
            "warnings": self.warnings,
            "flagged": self.flagged,
        }
        if include_rows:
            data["rows"] = self.expanded_rows()
        if include_cells:
            data["cells"] = [cell.to_dict() for cell in self.cells]
        return data


def parse_markdown_table(
    lines: list[str],
    *,
    document_id: int,
    page_number: int | None = None,
    table_index: int = 0,
    title: str | None = None,
    locator: dict | None = None,
    header_rows: int = 1,
) -> Table:
    """Build a :class:`Table` from raw Markdown table lines.

    ``lines`` must include the header, the delimiter row, and all data rows.
    """
    if not lines:
        return Table(
            page_number=page_number,
            table_index=table_index,
            title=title,
            locator=locator or {},
            header_rows=1,
        )

    def split_row(line: str) -> list[str]:
        text = line.strip()
        if text.startswith("|"):
            text = text[1:]
        if text.endswith("|"):
            text = text[:-1]
        return [clean_cell(cell) for cell in text.split("|")]

    def is_separator(row: list[str]) -> bool:
        return bool(row) and all(cell and set(cell) <= set("-: ") for cell in row)

    header = split_row(lines[0])
    width = len(header)
    if width == 0:
        return Table(
            page_number=page_number,
            table_index=table_index,
            title=title,
            locator=locator or {},
            header_rows=1,
        )

    data_rows: list[list[str]] = []
    for line in lines[1:]:
        cells = split_row(line)
        if is_separator(cells):
            continue
        data_rows.append(cells)

    grid = [header]
    grid.extend(data_rows)
    header_rows = max(1, min(header_rows, len(grid)))

    cells: list[TableCell] = []
    for row_index, row in enumerate(grid):
        padded = row + [""] * (width - len(row))
        padded = padded[:width]
        is_header = row_index < header_rows
        for column_index, value in enumerate(padded):
            if is_header:
                row_label = None
            else:
                row_label = padded[0]
            header_parts = [
                grid[h][column_index]
                for h in range(header_rows)
                if column_index < len(grid[h]) and grid[h][column_index]
            ]
            cells.append(
                TableCell(
                    value=value,
                    row_index=row_index,
                    column_index=column_index,
                    row_label=row_label,
                    column_header=" > ".join(header_parts) or None,
                    is_header=is_header,
                    header_level=row_index + 1 if is_header else 0,
                )
            )
    return Table(
        cells=cells,
        page_number=page_number,
        table_index=table_index,
        title=title,
        locator=locator or {},
        header_rows=header_rows,
    )


def store_tables(conn: sqlite3.Connection, *, document_id: int, tables: list[Table]) -> list[int]:
    now = _now()
    ids: list[int] = []
    for table in tables:
        cur = conn.execute(
            """INSERT INTO document_tables
               (document_id, page_number, table_index, title, locator, header_rows,
                row_count, column_count, raw_rows, warnings, flagged, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                document_id,
                table.page_number or 0,
                table.table_index,
                table.title,
                json.dumps(table.locator, ensure_ascii=False, sort_keys=True),
                table.header_rows,
                table.row_count,
                table.column_count,
                json.dumps(table.raw_rows, ensure_ascii=False),
                json.dumps(table.warnings, ensure_ascii=False),
                int(table.flagged),
                now,
            ),
        )
        table_id = int(cur.lastrowid)
        table.id = table_id
        table.document_id = document_id
        for cell in table.cells:
            conn.execute(
                """INSERT INTO table_cells
                   (table_id, row_index, column_index, row_label, column_header,
                    value, is_header, header_level, row_span, col_span, bbox, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    table_id,
                    cell.row_index,
                    cell.column_index,
                    cell.row_label,
                    cell.column_header,
                    cell.value,
                    int(cell.is_header),
                    cell.header_level,
                    cell.row_span,
                    cell.col_span,
                    cell.bbox,
                    now,
                ),
            )
        ids.append(table_id)
    return ids


def wipe_tables(conn: sqlite3.Connection, document_id: int) -> None:
    conn.execute(
        "DELETE FROM table_cells WHERE table_id IN "
        "(SELECT id FROM document_tables WHERE document_id = ?)",
        (document_id,),
    )
    conn.execute("DELETE FROM document_tables WHERE document_id = ?", (document_id,))


def _row_to_table(row: sqlite3.Row, cells: list[sqlite3.Row]) -> Table:
    try:
        locator = json.loads(row["locator"]) if isinstance(row["locator"], str) else row["locator"]
    except json.JSONDecodeError:
        locator = {}
    table = Table(
        page_number=row["page_number"] or None,
        table_index=row["table_index"],
        title=row["title"],
        locator=locator or {},
        header_rows=row["header_rows"],
        id=row["id"],
        document_id=row["document_id"],
        raw_rows=_json_list(row["raw_rows"]),
        warnings=_json_list(row["warnings"]),
        flagged=bool(row["flagged"]),
    )
    table.cells = [
        TableCell(
            value=cell["value"],
            row_index=cell["row_index"],
            column_index=cell["column_index"],
            row_label=cell["row_label"],
            column_header=cell["column_header"],
            is_header=bool(cell["is_header"]),
            header_level=cell["header_level"],
            row_span=cell["row_span"],
            col_span=cell["col_span"],
            bbox=cell["bbox"],
        )
        for cell in cells
    ]
    return table


def _load_cells(conn: sqlite3.Connection, table_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT row_index, column_index, row_label, column_header, value,
                  is_header, header_level, row_span, col_span, bbox
           FROM table_cells WHERE table_id = ?
           ORDER BY row_index, column_index""",
        (table_id,),
    ).fetchall()


def _json_list(value: Any) -> list:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def list_tables_for_document(conn: sqlite3.Connection, document_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT id, document_id, page_number, table_index, title, locator,
                  header_rows, row_count, column_count, raw_rows, warnings,
                  flagged, created_at
           FROM document_tables WHERE document_id = ?
           ORDER BY COALESCE(page_number, 0), table_index""",
        (document_id,),
    ).fetchall()
    tables = []
    for row in rows:
        try:
            locator = (
                json.loads(row["locator"]) if isinstance(row["locator"], str) else row["locator"]
            )
        except json.JSONDecodeError:
            locator = {}
        tables.append(
            {
                "id": row["id"],
                "document_id": row["document_id"],
                "page_number": row["page_number"],
                "table_index": row["table_index"],
                "title": row["title"],
                "locator": locator or {},
                "header_rows": row["header_rows"],
                "row_count": row["row_count"],
                "column_count": row["column_count"],
                "raw_rows": _json_list(row["raw_rows"]),
                "warnings": _json_list(row["warnings"]),
                "flagged": bool(row["flagged"]),
                "cell_count": len(_load_cells(conn, row["id"])),
            }
        )
    return tables


def get_table(conn: sqlite3.Connection, document_id: int, table_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM document_tables WHERE id = ? AND document_id = ?",
        (table_id, document_id),
    ).fetchone()
    if row is None:
        return None
    table = _row_to_table(row, _load_cells(conn, table_id))
    return table.to_dict()


def get_table_by_id(conn: sqlite3.Connection, table_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM document_tables WHERE id = ?", (table_id,)).fetchone()
    if row is None:
        return None
    table = _row_to_table(row, _load_cells(conn, table_id))
    return table.to_dict()


def search_table_cells(conn: sqlite3.Connection, query: str, *, limit: int = 20) -> list[dict]:
    tokens = [
        token.lower() for token in _TOKEN_RE.findall(query or "") if token.lower() not in _STOPWORDS
    ]
    if not tokens:
        return []

    conditions: list[str] = []
    params: list[Any] = []
    for token in tokens:
        pattern = f"%{token}%"
        conditions.append(
            "(LOWER(tc.value) LIKE ? OR LOWER(tc.row_label) LIKE ? "
            "OR LOWER(tc.column_header) LIKE ? OR LOWER(dt.title) LIKE ?)"
        )
        params.extend([pattern, pattern, pattern, pattern])
    params.append(max(1, min(int(limit), 200)))

    rows = conn.execute(
        f"""
        SELECT tc.table_id, tc.row_index, tc.column_index, tc.row_label,
               tc.column_header, tc.value, tc.is_header, tc.header_level,
               tc.row_span, tc.col_span,
               dt.document_id, dt.page_number, dt.table_index, dt.title,
               d.title AS document_title
        FROM table_cells tc
        JOIN document_tables dt ON dt.id = tc.table_id
        JOIN documents d ON d.id = dt.document_id
        WHERE {" AND ".join(conditions)}
        ORDER BY dt.document_id, COALESCE(dt.page_number, 0), dt.table_index,
                 tc.row_index, tc.column_index
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [dict(row) for row in rows]
