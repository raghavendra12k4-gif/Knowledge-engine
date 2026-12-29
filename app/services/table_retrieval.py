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

_ORDINALS = {
    "first": "1st",
    "second": "2nd",
    "third": "3rd",
    "fourth": "4th",
    "fifth": "5th",
}
_ROMAN = {"i": "i", "ii": "ii", "iii": "iii", "iv": "iv", "v": "v",
          "vi": "vi", "vii": "vii", "viii": "viii", "ix": "ix", "x": "x",
          "xi": "xi", "xii": "xii"}


@dataclass(frozen=True)
class TableQueryIntent:
    """Deterministic interpretation of a table question."""

    kind: str
    normalized_query: str
    annual: bool = False
    aggregate: bool = False
    deadline: bool = False
    range_number: float | None = None
    range_min: float | None = None
    range_max: float | None = None
    row_only: bool = False
    column_only: bool = False
    multi_cell: bool = False


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE_LOCAL.findall(text or "")
        if t.lower() not in _STOPWORDS and len(t) > 1
    }


def normalize_table_query(query: str) -> str:
    """Normalize table-language expressions without adding synonyms."""
    text = re.sub(r"\s+", " ", query or "").strip().lower()
    text = re.sub(r"\b(?:₹|rs\.?|inr)\s*", "rupees ", text)
    text = re.sub(r"\b([0-9]+)(?:st|nd|rd|th)\b", r"\1", text)
    text = re.sub(r"\bfirst[- ]year\b", "annual", text)
    for word, ordinal in _ORDINALS.items():
        text = re.sub(rf"\b{word}\b", ordinal, text)
    text = re.sub(r"\b(nursery|kg[- ]?(?:i|ii))\b", lambda m: m.group(1).replace(" ", " "), text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:km|kilometers?)\b", r"\1 km", text)
    text = re.sub(r"\b(per\s+year|annually|annual)\b", "annual", text)
    text = re.sub(r"\b(on\s+or\s+before|due\s+(?:by|on)?|deadline)\b", "deadline", text)
    text = re.sub(
        r"\bnursery\s*(?:to|-|–|—)\s*kg\s*(?:ii|2)\b",
        "nursery-kg ii",
        text,
    )
    text = re.sub(
        r"\bclass\s*([ivx]+)\s*(?:to|-|–|—)\s*([ivx]+)\b",
        r"class \1-\2",
        text,
    )
    return text


def _canonical_class(text: str) -> str:
    normalized = normalize_table_query(text)
    nursery = re.search(r"\bnursery(?:-|\s)kg\s*(?:ii|2)\b", normalized)
    if nursery:
        return "nursery-kg ii"
    match = re.search(r"\bclass\s*([ivx]+)\s*(?:-|to)\s*([ivx]+)\b", normalized)
    return f"class {match.group(1)}-{match.group(2)}" if match else normalized


def parse_table_query_intent(query: str) -> TableQueryIntent:
    """Classify table intent deterministically from the question wording."""
    normalized = normalize_table_query(query)
    lower = normalized
    annual = bool(re.search(r"\bannual\b", lower))
    aggregate = bool(re.search(r"\b(?:total|annual|sum|aggregate)\b", lower))
    deadline = bool(re.search(r"\b(?:deadline|installment|due)\b", lower))
    multi_cell = bool(
        re.search(r"\b(?:all|each|every|multiple|compare|list)\b", lower)
        or " and " in lower
    )

    range_number = None
    distance_match = re.search(r"\b(\d+(?:\.\d+)?)\s*km\b", lower)
    if distance_match:
        range_number = float(distance_match.group(1))

    explicit_range = re.search(
        r"\b(?:from\s+)?(\d+(?:\.\d+)?)\s*(?:to|-|–|—)\s*(\d+(?:\.\d+)?)",
        lower,
    )
    range_min = float(explicit_range.group(1)) if explicit_range else None
    range_max = float(explicit_range.group(2)) if explicit_range else None

    if (range_number is not None or range_min is not None) and not deadline:
        kind = "range"
    elif annual and aggregate:
        kind = "annual_total"
    elif deadline:
        kind = "deadline"
    elif multi_cell:
        kind = "multi_cell"
    elif re.search(r"\b(?:what|which|how much|value|fee|price)\b", lower) and re.search(
        r"\b(?:class|nursery|kg|installment|distance|km)\b", lower
    ):
        kind = "cell"
    else:
        kind = "cell"

    row_only = kind in {"deadline", "range"} and not re.search(
        r"\b(?:class|column|header|tuition|fee)\b", lower
    )
    column_only = bool(re.search(r"\b(?:column|headers?)\b", lower))
    return TableQueryIntent(
        kind=kind,
        normalized_query=normalized,
        annual=annual,
        aggregate=aggregate,
        deadline=deadline,
        range_number=range_number,
        range_min=range_min,
        range_max=range_max,
        row_only=row_only,
        column_only=column_only,
        multi_cell=multi_cell,
    )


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


def _range_bounds(text: str) -> tuple[float | None, float | None]:
    values = [
        float(value)
        for value in re.findall(r"\d+(?:\.\d+)?", text or "")
    ]
    if not values:
        return None, None
    return values[0], values[-1]


def _range_contains(text: str, number: float) -> bool:
    lower = (text or "").lower()
    if "km" not in lower and "distance" not in lower:
        return False
    minimum, maximum = _range_bounds(lower)
    if minimum is None:
        return False
    if "above" in lower:
        return number >= minimum
    if maximum is None:
        return number <= minimum
    return minimum <= number <= maximum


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
    intent = parse_table_query_intent(query)
    qtokens = _tokens(intent.normalized_query)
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
            range_match = (
                intent.kind == "range"
                and intent.range_number is not None
                and _range_contains(label_orig, intent.range_number)
            )
            aggregate_match = (
                intent.kind == "annual_total"
                and label_orig.strip().lower() == "total"
            )
            deadline_ordinal_match = False
            if intent.kind == "deadline":
                query_ordinals = re.findall(r"\b(?:1st|2nd|3rd|4th|5th)\b", intent.normalized_query)
                deadline_ordinal_match = bool(query_ordinals) and any(
                    ordinal in label_orig.lower() for ordinal in query_ordinals
                )
            if intent.kind == "deadline":
                if deadline_ordinal_match:
                    matched_row_labels[label_key] = (label_orig, cell_list)
            elif intent.kind == "range":
                if range_match:
                    matched_row_labels[label_key] = (label_orig, cell_list)
            elif range_match or aggregate_match:
                matched_row_labels[label_key] = (label_orig, cell_list)
            elif intent.kind != "annual_total" and (
                (label_tokens and label_tokens & qtokens)
                or any(
                    re.search(r"\b" + re.escape(qt) + r"\b", label_orig.lower())
                    for qt in qtokens
                )
            ):
                matched_row_labels[label_key] = (label_orig, cell_list)
        for header_key, (header_orig, cell_list) in col_headers.items():
            header_tokens = _tokens(header_orig)
            range_match = (
                intent.kind == "range"
                and intent.range_number is not None
                and _range_contains(header_orig, intent.range_number)
            )
            annual_class_match = (
                intent.kind == "annual_total"
                and _canonical_class(header_orig) == _canonical_class(intent.normalized_query)
            )
            if intent.kind == "annual_total" and not annual_class_match:
                query_has_nursery = "nursery" in intent.normalized_query
                header_has_nursery = "nursery" in _canonical_class(header_orig)
                annual_class_match = query_has_nursery and header_has_nursery
            if intent.kind == "range":
                if range_match:
                    matched_col_headers[header_key] = (header_orig, cell_list)
            elif intent.kind == "annual_total":
                if annual_class_match:
                    matched_col_headers[header_key] = (header_orig, cell_list)
            elif range_match or (header_tokens and header_tokens & qtokens):
                matched_col_headers[header_key] = (header_orig, cell_list)
            elif any(re.search(r"\b" + re.escape(qt) + r"\b", header_orig.lower()) for qt in qtokens):
                matched_col_headers[header_key] = (header_orig, cell_list)

        if not matched_row_labels and not matched_col_headers:
            continue

        # Row context: all values in each row, to help match tokens like
        # "North" that appear in a sibling cell of the target row.
        row_context: dict[int, str] = {}
        for cell in cells:
            row_context.setdefault(int(cell["row_index"]), [])
            row_context[int(cell["row_index"])].append(cell["value"] or "")
        row_context = {r: " ".join(v) for r, v in row_context.items()}

        row_pairs = list(matched_row_labels.items())
        header_pairs = list(matched_col_headers.items())
        selected_pairs: list[tuple[str, str, sqlite3.Row, sqlite3.Row]] = []

        if intent.kind in {"deadline", "range"} and row_pairs:
            for rlabel_key, (rlabel_orig, rcells) in row_pairs:
                row_indices = {int(c["row_index"]) for c in rcells}
                for cell in cells:
                    if int(cell["row_index"]) not in row_indices or cell["is_header"]:
                        continue
                    selected_pairs.append(
                        (rlabel_orig, cell["column_header"] or "", cell, cell)
                    )
        elif intent.column_only and header_pairs:
            for cheader_key, (cheader_orig, ccells) in header_pairs:
                col_indices = {int(c["column_index"]) for c in ccells}
                for cell in cells:
                    if int(cell["column_index"]) not in col_indices or cell["is_header"]:
                        continue
                    selected_pairs.append(
                        (cell["row_label"] or "", cheader_orig, cell, cell)
                    )
        elif intent.kind == "range" and header_pairs:
            for cheader_key, (cheader_orig, ccells) in header_pairs:
                col_indices = {int(c["column_index"]) for c in ccells}
                candidate_rows = [
                    cell for cell in cells
                    if int(cell["column_index"]) in col_indices
                    and not cell["is_header"]
                ]
                if intent.annual:
                    candidate_rows = [
                        cell for cell in candidate_rows
                        if (cell["row_label"] or "").strip().lower() == "total"
                    ]
                for cell in candidate_rows:
                    selected_pairs.append(
                        (cell["row_label"] or "", cheader_orig, cell, cell)
                    )
        elif intent.kind == "annual_total" and row_pairs and header_pairs:
            row_indices = {
                int(c["row_index"])
                for _, (_, rcells) in row_pairs
                for c in rcells
            }
            col_indices = {
                int(c["column_index"])
                for _, (_, ccells) in header_pairs
                for c in ccells
            }
            for cell in cells:
                if (
                    int(cell["row_index"]) in row_indices
                    and int(cell["column_index"]) in col_indices
                    and not cell["is_header"]
                ):
                    selected_pairs.append(
                        (
                            cell["row_label"] or "",
                            cell["column_header"] or "",
                            cell,
                            cell,
                        )
                    )
        else:
            for rlabel_key, (rlabel_orig, rcells) in row_pairs:
                for cheader_key, (cheader_orig, ccells) in header_pairs:
                    row_indices = {int(c["row_index"]) for c in rcells}
                    col_indices = {int(c["column_index"]) for c in ccells}
                    for cell in cells:
                        if (
                            int(cell["row_index"]) in row_indices
                            and int(cell["column_index"]) in col_indices
                            and not cell["is_header"]
                        ):
                            selected_pairs.append(
                                (rlabel_orig, cheader_orig, cell, cell)
                            )

        for rlabel_orig, cheader_orig, cell, _ in selected_pairs:
            score = _score_cell(
                qtokens,
                rlabel_orig,
                cheader_orig,
                cell["value"],
                row_context.get(int(cell["row_index"]), ""),
            )
            intent_exact = (
                (intent.kind == "deadline" and bool(matched_row_labels))
                or (intent.kind == "range" and bool(matched_row_labels or matched_col_headers))
                or (intent.kind == "annual_total" and bool(matched_row_labels and matched_col_headers))
            )
            if intent_exact:
                score = max(score, 1.0)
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

    duplicate_intents: dict[tuple[int, str, str], set[str]] = {}
    for match in near_top:
        intent = (
            match.table_id,
            (match.row_label or "").strip().lower(),
            (match.column_header or "").strip().lower(),
        )
        duplicate_intents.setdefault(intent, set()).add((match.value or "").strip())
    duplicate_row_column_intent = any(
        len(values) > 1
        for values in duplicate_intents.values()
    )

    if duplicate_row_column_intent:
        result.ambiguous = True
        result.ambiguity_type = "duplicate_row_column"
        result.reason = "multiple table cells satisfy the same row-label / column-header intent"
    elif len(distinct_tables) > 1 and len({(m.value or "").strip() for m in near_top}) == 1:
        result.ambiguity_type = "duplicate_values"
        result.reason = "near-top matches contain duplicate values"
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
