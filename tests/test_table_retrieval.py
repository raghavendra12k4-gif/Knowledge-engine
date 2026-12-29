"""Tests for structured table retrieval (table_retrieval)."""

import time
from pathlib import Path

import pymupdf
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from app.core.db import connect, run_migrations
from app.services.abstention import should_abstain
from app.services.extract import _pdf_page_blocks
from app.services.rag import build_rag_context, render_context
from app.services.table_retrieval import (
    parse_table_query_intent,
    retrieve_cells,
)
from app.services.tables import Table, TableCell, store_tables


def _conn():
    import tempfile
    from pathlib import Path
    path = Path(tempfile.mktemp(suffix=".db"))
    conn = connect(path)
    run_migrations(conn)
    # Seed a document so FK constraints on document_tables pass.
    conn.execute(
        "INSERT INTO documents (id, kind, title, path, mime, status, tags, created_at, updated_at) "
        "VALUES (1, 'docx', 't.docx', 't.docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'ready', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO documents (id, kind, title, path, mime, status, tags, created_at, updated_at) "
        "VALUES (2, 'docx', 't2.docx', 't2.docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'ready', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    conn.commit()
    return conn


def _store_sales_table(conn, document_id=1):
    """Store a simple sales table: Region | Q1 | Q2."""
    table = Table(
        page_number=1,
        table_index=0,
        title="Sales",
        locator={"type": "docx", "document_id": document_id},
        header_rows=1,
        cells=[
            TableCell(value="Region", row_index=0, column_index=0, is_header=True, header_level=1),
            TableCell(value="Q1", row_index=0, column_index=1, is_header=True, header_level=1),
            TableCell(value="Q2", row_index=0, column_index=2, is_header=True, header_level=1),
            TableCell(value="North", row_index=1, column_index=0, row_label="North", column_header="Region"),
            TableCell(value="10", row_index=1, column_index=1, row_label="North", column_header="Q1"),
            TableCell(value="20", row_index=1, column_index=2, row_label="North", column_header="Q2"),
            TableCell(value="South", row_index=2, column_index=0, row_label="South", column_header="Region"),
            TableCell(value="30", row_index=2, column_index=1, row_label="South", column_header="Q1"),
            TableCell(value="40", row_index=2, column_index=2, row_label="South", column_header="Q2"),
        ],
    )
    table_id = store_tables(conn, document_id=document_id, tables=[table])[0]
    conn.commit()
    return table_id


def _store_multi_header_table(conn, document_id=1):
    """Store a table with two header rows: Category > Subcategory."""
    table = Table(
        page_number=1,
        table_index=0,
        title="Multi",
        locator={"type": "docx", "document_id": document_id},
        header_rows=2,
        cells=[
            # Row 0: super headers (merged)
            TableCell(value="Category", row_index=0, column_index=0, is_header=True, header_level=1, col_span=2),
            TableCell(value="Metrics", row_index=0, column_index=1, is_header=True, header_level=1, col_span=2),
            # Row 1: sub headers
            TableCell(value="Type", row_index=1, column_index=0, is_header=True, header_level=2),
            TableCell(value="Region", row_index=1, column_index=1, is_header=True, header_level=2),
            TableCell(value="Q1", row_index=1, column_index=2, is_header=True, header_level=2),
            TableCell(value="Q2", row_index=1, column_index=3, is_header=True, header_level=2),
            # Data rows
            TableCell(value="Sales", row_index=2, column_index=0, row_label="Sales", column_header="Type"),
            TableCell(value="North", row_index=2, column_index=1, row_label="Sales", column_header="Region"),
            TableCell(value="10", row_index=2, column_index=2, row_label="Sales", column_header="Q1"),
            TableCell(value="20", row_index=2, column_index=3, row_label="Sales", column_header="Q2"),
        ],
    )
    table_id = store_tables(conn, document_id=document_id, tables=[table])[0]
    conn.commit()
    return table_id


def _store_duplicate_labels_table(conn, document_id=1):
    """Store a table with duplicate row labels across tables."""
    table = Table(
        page_number=1,
        table_index=0,
        title="Dup",
        locator={"type": "docx", "document_id": document_id},
        header_rows=1,
        cells=[
            TableCell(value="Item", row_index=0, column_index=0, is_header=True, header_level=1),
            TableCell(value="Price", row_index=0, column_index=1, is_header=True, header_level=1),
            TableCell(value="Widget", row_index=1, column_index=0, row_label="Widget", column_header="Item"),
            TableCell(value="5", row_index=1, column_index=1, row_label="Widget", column_header="Price"),
        ],
    )
    table_id = store_tables(conn, document_id=document_id, tables=[table])[0]
    conn.commit()
    return table_id


# --- exact match ---

def test_exact_row_column_match():
    conn = _conn()
    try:
        table_id = _store_sales_table(conn)
        result = retrieve_cells(conn, "North Q1")
        assert not result.ambiguous
        assert result.has_exact
        best = result.best
        assert best is not None
        assert best.value == "10"
        assert best.table_id == table_id
        assert best.row_label == "North"
        assert best.column_header == "Q1"
        assert best.locator["table_id"] == table_id
    finally:
        conn.close()


def test_alternate_phrasing_same_cell():
    conn = _conn()
    try:
        _store_sales_table(conn)
        r1 = retrieve_cells(conn, "North Q1")
        r2 = retrieve_cells(conn, "Q1 North")
        r3 = retrieve_cells(conn, "North's Q1")
        vals = {r.best.value for r in [r1, r2, r3] if r.best and r.best.score >= 1.0}
        assert vals == {"10"}
    finally:
        conn.close()


def test_multiple_cells_from_same_table_are_all_retrieved():
    conn = _conn()
    try:
        _store_sales_table(conn)
        ctx = build_rag_context(conn, "North Q1 Q2", token_budget=None)
        structured = [
            source
            for source in ctx.sources
            if source.retrieval_type == "structured_table"
        ]
        target_cells = {(1, 1), (1, 2)}
        target = [
            source
            for source in structured
            if (source.row_index, source.column_index) in target_cells
        ]
        assert {
            (source.row_index, source.column_index) for source in target
        } == target_cells
        assert all(source.chunk_id is None for source in target)
        assert {source.value for source in target} == {"10", "20"}
        assert all(source.table_id == target[0].table_id for source in target)
    finally:
        conn.close()


def test_exact_table_cell_survives_abstention_gate():
    conn = _conn()
    try:
        _store_sales_table(conn)
        ctx = build_rag_context(conn, "North Q1", token_budget=None)
        source = next(
            s
            for s in ctx.sources
            if s.retrieval_type == "structured_table" and s.exact_match
        )
        assert source.table_title == "Sales"
        assert source.row_label == "North"
        assert source.column_header == "Q1"
        assert source.value == "10"
        assert source.text == "North | Q1 | 10"
        rendered = render_context(ctx.sources)
        assert "Table: Sales" in rendered
        assert "Row: North" in rendered
        assert "Column: Q1" in rendered
        assert "Value: 10" in rendered
        assert "North | Q1 | 10" in rendered
        decision = should_abstain(ctx.sources, query="North Q1")
        assert decision.abstain is False
        assert decision.reason == "sufficient_evidence"
        assert decision.evidence_summary["top_structured_score"] == 1.0
    finally:
        conn.close()


# --- missing cells ---

def test_missing_cell_reports_empty():
    conn = _conn()
    try:
        _store_sales_table(conn)
        result = retrieve_cells(conn, "North Q3")
        assert not result.has_exact
        assert result.best is None or result.best.score < 1.0
        assert result.missing
    finally:
        conn.close()


def test_nonexistent_row_label():
    conn = _conn()
    try:
        _store_sales_table(conn)
        result = retrieve_cells(conn, "East Q1")
        assert not result.has_exact
        assert result.missing
    finally:
        conn.close()


# --- multiple header rows ---

def test_multi_header_row_match():
    conn = _conn()
    try:
        table_id = _store_multi_header_table(conn)
        result = retrieve_cells(conn, "Sales North Q1")
        assert result.has_exact
        best = result.best
        assert best is not None
        assert best.value == "10"
        assert best.table_id == table_id
    finally:
        conn.close()


# --- ambiguous tables (duplicate labels) ---

def test_duplicate_row_labels_across_tables_is_ambiguous():
    conn = _conn()
    try:
        _store_duplicate_labels_table(conn)
        # Same document, second table with same row label
        table2 = Table(
            page_number=1,
            table_index=1,
            title="Dup2",
            locator={"type": "docx", "document_id": 1},
            header_rows=1,
            cells=[
                TableCell(value="Item", row_index=0, column_index=0, is_header=True, header_level=1),
                TableCell(value="Price", row_index=0, column_index=1, is_header=True, header_level=1),
                TableCell(value="Widget", row_index=1, column_index=0, row_label="Widget", column_header="Item"),
                TableCell(value="99", row_index=1, column_index=1, row_label="Widget", column_header="Price"),
            ],
        )
        store_tables(conn, document_id=1, tables=[table2])
        conn.commit()

        result = retrieve_cells(conn, "Widget Price")
        assert result.ambiguous
        assert len(result.matches) >= 2
    finally:
        conn.close()


def test_rag_context_preserves_table_ambiguity():
    conn = _conn()
    try:
        _store_duplicate_labels_table(conn)
        table2 = Table(
            page_number=1,
            table_index=1,
            title="Dup2",
            locator={"type": "docx", "document_id": 1},
            header_rows=1,
            cells=[
                TableCell(value="Item", row_index=0, column_index=0, is_header=True, header_level=1),
                TableCell(value="Price", row_index=0, column_index=1, is_header=True, header_level=1),
                TableCell(value="Widget", row_index=1, column_index=0, row_label="Widget", column_header="Item"),
                TableCell(value="99", row_index=1, column_index=1, row_label="Widget", column_header="Price"),
            ],
        )
        store_tables(conn, document_id=1, tables=[table2])
        conn.commit()

        ctx = build_rag_context(conn, "Widget Price", token_budget=None)

        assert ctx.table_ambiguity is not None
        assert ctx.table_ambiguity["type"] == "multiple_tables"
        assert len(ctx.table_ambiguity["matches"]) >= 2
    finally:
        conn.close()


def test_duplicate_row_labels_within_one_table_is_ambiguous():
    conn = _conn()
    try:
        table_id = _store_sales_table(conn)
        conn.execute(
            """
            INSERT INTO table_cells (
                table_id, row_index, column_index, row_label, column_header,
                value, is_header, header_level, row_span, col_span, bbox,
                created_at
            ) VALUES (?, 3, 1, 'North', 'Q1', '99', 0, 0, 1, 1, NULL,
                      '2026-01-01T00:00:00Z')
            """,
            (table_id,),
        )
        conn.commit()

        result = retrieve_cells(conn, "North Q1")

        assert result.ambiguous
        assert result.ambiguity_type == "duplicate_row_column"
        assert len(result.matches) >= 2
    finally:
        conn.close()


def test_multiple_distinct_values_in_one_table_are_not_ambiguous():
    conn = _conn()
    try:
        _store_sales_table(conn)

        result = retrieve_cells(conn, "North Q1 Q2")

        assert not result.ambiguous
        assert {match.value for match in result.matches} >= {"10", "20"}
    finally:
        conn.close()


# --- document filtering ---

def test_document_filtering():
    conn = _conn()
    try:
        _store_sales_table(conn, document_id=1)
        _store_sales_table(conn, document_id=2)
        result = retrieve_cells(conn, "North Q1", document_id=1)
        assert result.has_exact
        assert all(m.document_id == 1 for m in result.matches)
    finally:
        conn.close()


# --- cell value lookup ---

def test_get_cell_value():
    conn = _conn()
    try:
        table_id = _store_sales_table(conn)
        from app.services.table_retrieval import get_cell_value
        val = get_cell_value(conn, table_id, 1, 1)
        assert val == "10"
        assert get_cell_value(conn, table_id, 99, 99) is None
    finally:
        conn.close()


def test_reference_pdf_extracts_hierarchical_headers_and_original_grid():
    path = Path(__file__).parent / "fixtures" / "School Fee Details 26-27.pdf"
    with pymupdf.open(path) as document:
        assert document.page_count == 2
        page1_tables = _pdf_page_blocks(document[0])[1]
        page2_tables = _pdf_page_blocks(document[1])[1]

    assert len(page1_tables) == 1
    tuition = page1_tables[0]
    assert tuition.title == "TUITION FEE DETAILS"
    assert tuition.header_rows == 1
    assert tuition.raw_rows[0][0] == "TUITION FEE DETAILS"
    assert tuition.expanded_rows()[0][3] == "Class VI to VIII"

    assert len(page2_tables) == 2
    transport_schedule = page2_tables[0]
    assert transport_schedule.header_rows == 2
    assert transport_schedule.expanded_rows()[0][3] == "10< TO"
    assert transport_schedule.expanded_rows()[1][3] == "15 KM"
    assert len(transport_schedule.raw_rows) == 10

    distance_schedule = page2_tables[1]
    assert distance_schedule.title == "TRANSPORT FEE DETAILS 2026-27"
    assert distance_schedule.header_rows == 0
    assert len(distance_schedule.raw_rows) == 10


def test_reference_pdf_structured_queries():
    path = Path(__file__).parent / "fixtures" / "School Fee Details 26-27.pdf"
    conn = _conn()
    try:
        with pymupdf.open(path) as document:
            tables = []
            for page in document:
                tables.extend(_pdf_page_blocks(page)[1])
            table_ids = store_tables(conn, document_id=1, tables=tables)
            conn.commit()

        annual = retrieve_cells(conn, "Annual tuition for Class VI-VIII")
        assert annual.best is not None
        assert annual.best.value == "32400"
        assert annual.best.column_header == "Class VI to VIII"

        nursery = retrieve_cells(conn, "First-year Nursery tuition")
        assert nursery.best is not None
        assert nursery.best.value == "23000"
        assert nursery.best.column_header == "Nursery To KG-II"

        deadline = retrieve_cells(conn, "Second installment deadline")
        assert deadline.best is not None
        assert "10th July" in deadline.best.row_label

        twelve_km = retrieve_cells(conn, "Transport for 12 km annually")
        assert twelve_km.best is not None
        assert twelve_km.best.value in {"18000", "18000 PER YEAR"}

        eight_km = retrieve_cells(conn, "Transport for 8 km annually")
        assert eight_km.best is not None
        assert eight_km.best.value in {"16000", "16000 PER YEAR"}

        assert table_ids
    finally:
        conn.close()


def test_reference_pdf_keeps_admission_and_late_fine_as_page_text():
    path = Path(__file__).parent / "fixtures" / "School Fee Details 26-27.pdf"
    with pymupdf.open(path) as document:
        page_text = "\n".join(page.get_text("text") for page in document)

    assert "Admission Fees" in page_text
    assert "10000/-" in page_text
    assert "Fine for Rs. 10/- per day (School Fees)" in page_text


def test_table_query_intent_normalizes_ordinals_ranges_and_annuals():
    deadline = parse_table_query_intent("What is the second installment deadline?")
    assert deadline.kind == "deadline"
    assert "2nd" in deadline.normalized_query

    distance = parse_table_query_intent("What is the annual transport fee for 12 km?")
    assert distance.kind == "range"
    assert distance.range_number == 12
    assert distance.annual

    total = parse_table_query_intent("Annual tuition for Class VI-VIII")
    assert total.kind == "annual_total"
    assert total.aggregate


# --- end-to-end via API uploads ---

def _upload(client, name, content, mime):
    response = client.post("/api/documents/upload", files={"file": (name, content, mime)})
    assert response.status_code == 200, response.text
    return response.json()["document"]["id"]


def _wait_ready(client, doc_id, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] not in ("queued", "processing"):
            return doc
        time.sleep(0.05)
    return client.get(f"/api/documents/{doc_id}").json()


def _docx_sales_table() -> bytes:
    doc = Document()
    doc.add_heading("Sales", level=1)
    table = doc.add_table(rows=3, cols=3)
    table.style = "Table Grid"
    values = [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            table.cell(row_index, column_index).text = value
    # Make header row bold
    for cell in table.rows[0].cells:
        for para in cell.paragraphs:
            for run in para.runs:
                run.font.bold = True
    buffer = __import__("io").BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def test_api_docx_structured_retrieval(client):
    DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    doc_id = _upload(client, "sales.docx", _docx_sales_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        tables = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables) == 1
        table_id = tables[0]["id"]

        result = retrieve_cells(conn, "North Q1", document_id=doc_id)
        assert result.has_exact
        assert result.best.value == "10"
        assert result.best.table_id == table_id
        assert result.best.locator["table_id"] == table_id
        assert result.best.locator["row_index"] == 1
        assert result.best.locator["column_index"] == 1
    finally:
        conn.close()


def test_api_docx_multi_header(client):
    DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    doc = Document()
    doc.add_heading("Report", level=1)
    # Two header rows
    table = doc.add_table(rows=3, cols=4)
    table.style = "Table Grid"
    values = [
        ["Category", "Category", "Metrics", "Metrics"],
        ["Type", "Region", "Q1", "Q2"],
        ["Sales", "North", "10", "20"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            table.cell(row_index, column_index).text = value
    for cell in table.rows[0].cells + table.rows[1].cells:
        for para in cell.paragraphs:
            for run in para.runs:
                run.font.bold = True
    buffer = __import__("io").BytesIO()
    doc.save(buffer)
    doc_id = _upload(client, "multi.docx", buffer.getvalue(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        tables = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables) == 1
        assert tables[0]["header_rows"] == 2

        result = retrieve_cells(conn, "Sales North Q1", document_id=doc_id)
        assert result.has_exact
        assert result.best.value == "10"
    finally:
        conn.close()


def test_api_pptx_structured_retrieval(client):
    PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # blank
    shape = slide.shapes.add_table(3, 3, Inches(1), Inches(1), Inches(4), Inches(2))
    tbl = shape.table
    values = [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            tbl.cell(row_index, column_index).text = value
    buffer = __import__("io").BytesIO()
    prs.save(buffer)
    doc_id = _upload(client, "sales.pptx", buffer.getvalue(), PPTX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        tables = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables) == 1

        result = retrieve_cells(conn, "North Q1", document_id=doc_id)
        assert result.has_exact
        assert result.best.value == "10"
        assert result.best.page_number == 1
    finally:
        conn.close()


def test_api_pdf_structured_retrieval(client):
    doc = pymupdf.open()
    page = doc.new_page()
    x0, y0, x1, y1 = 72, 120, 420, 300
    rows, cols = 3, 3
    for i in range(cols + 1):
        x = x0 + (x1 - x0) * i / cols
        page.draw_line((x, y0), (x, y1), color=(0, 0, 0), width=1)
    for i in range(rows + 1):
        y = y0 + (y1 - y0) * i / rows
        page.draw_line((x0, y), (x1, y), color=(0, 0, 0), width=1)
    values = [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            x = x0 + (x1 - x0) * column_index / cols + 6
            y = y0 + (y1 - y0) * row_index / rows + 20
            page.insert_text((x, y), value, fontsize=10)
    data = doc.tobytes()
    doc.close()
    doc_id = _upload(client, "sales.pdf", data, "application/pdf")
    assert _wait_ready(client, doc_id, timeout=40)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        tables = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables) == 1

        result = retrieve_cells(conn, "North Q1", document_id=doc_id)
        assert result.has_exact
        assert result.best.value == "10"
        assert result.best.page_number == 1
    finally:
        conn.close()


def test_document_reprocess_cleans_tables(client):
    DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    doc_id = _upload(client, "sales.docx", _docx_sales_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        tables_before = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables_before) == 1
        old_table_id = tables_before[0]["id"]

        response = client.post(f"/api/documents/{doc_id}/reprocess")
        assert response.status_code == 200
        assert _wait_ready(client, doc_id)["status"] == "ready"

        tables_after = client.get(f"/api/documents/{doc_id}/tables").json()["tables"]
        assert len(tables_after) == 1
        new_table_id = tables_after[0]["id"]
        assert new_table_id != old_table_id

        # Old table cells are gone
        assert conn.execute(
            "SELECT COUNT(*) FROM table_cells WHERE table_id = ?", (old_table_id,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM document_tables WHERE id = ?", (old_table_id,)
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_document_deletion_removes_tables(client):
    DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    doc_id = _upload(client, "sales.docx", _docx_sales_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        run_migrations(conn)
        table_id = client.get(f"/api/documents/{doc_id}/tables").json()["tables"][0]["id"]

        response = client.delete(f"/api/documents/{doc_id}")
        assert response.status_code == 200

        assert conn.execute(
            "SELECT COUNT(*) FROM table_cells WHERE table_id = ?", (table_id,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM document_tables WHERE id = ?", (table_id,)
        ).fetchone()[0] == 0
    finally:
        conn.close()
