import io
import time

import pymupdf
from docx import Document
from test_a2_extraction import _pptx_bytes_with_table

from app.core.db import connect, run_migrations
from app.services.documents import create_document
from app.services.tables import Table, TableCell, get_table, store_tables

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def _wait_ready(client, doc_id, timeout=25):
    deadline = time.monotonic() + timeout
    document = None
    while time.monotonic() < deadline:
        document = client.get(f"/api/documents/{doc_id}").json()
        if document["status"] not in ("queued", "processing"):
            return document
        time.sleep(0.05)
    return document


def _upload(client, name, content, mime):
    response = client.post("/api/documents/upload", files={"file": (name, content, mime)})
    assert response.status_code == 200, response.text
    return response.json()["document"]["id"]


def _docx_with_table() -> bytes:
    document = Document()
    document.add_heading("Q1 results", level=1)
    document.add_paragraph("Summary paragraph.")
    table = document.add_table(rows=3, cols=3)
    table.style = "Table Grid"
    values = [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            table.cell(row_index, column_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pptx_bytes_with_merged_header() -> bytes:
    import io
    import zipfile

    def escape(value: str) -> str:
        return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def cell(value: str, *, grid_span: int = 1) -> str:
        span = f' gridSpan="{grid_span}"' if grid_span > 1 else ""
        return (
            f"<a:tc{span}><a:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{escape(value)}</a:t></a:r></a:p>"
            "</a:txBody></a:tc>"
        )

    header_row = "<a:tr>" + cell("Region", grid_span=2) + cell("Q2") + "</a:tr>"
    data_rows = "".join(
        "<a:tr>" + "".join(cell(value) for value in row) + "</a:tr>"
        for row in [
            ["North", "10", "20"],
            ["South", "30", "40"],
            ["East", "50", "60"],
        ]
    )
    grid = '<a:gridCol w="9600"/><a:gridCol w="9600"/><a:gridCol w="9600"/>'
    table = f"<a:tbl><a:tblGrid>{grid}</a:tblGrid>{header_row}{data_rows}</a:tbl>"
    slide_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Sales table</a:t></a:r></a:p></p:txBody></p:sp>
    <p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="2" name="Table"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>
      <p:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></p:xfrm>
      <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">{table}</a:graphicData></a:graphic>
    </p:graphicFrame>
  </p:spTree></p:cSld>
</p:sld>"""

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""
    presentation = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>
</p:presentation>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("ppt/presentation.xml", presentation)
        zf.writestr("ppt/_rels/presentation.xml.rels", rels)
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
    return buf.getvalue()


def _docx_with_merged_header() -> bytes:
    document = Document()
    document.add_heading("Merged header", level=1)
    table = document.add_table(rows=3, cols=3)
    table.style = "Table Grid"
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "Region"
    table.cell(0, 2).text = "Q2"
    table.cell(1, 0).text = "North"
    table.cell(1, 1).text = "10"
    table.cell(1, 2).text = "20"
    table.cell(2, 0).text = "South"
    table.cell(2, 1).text = "30"
    table.cell(2, 2).text = "40"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_with_table() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    x0, y0, x1, y1 = 72, 120, 420, 300
    rows, columns = 4, 3
    for index in range(columns + 1):
        x = x0 + (x1 - x0) * index / columns
        page.draw_line((x, y0), (x, y1), color=(0, 0, 0), width=1)
    for index in range(rows + 1):
        y = y0 + (y1 - y0) * index / rows
        page.draw_line((x0, y), (x1, y), color=(0, 0, 0), width=1)
    values = [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
        ["East", "50", "60"],
    ]
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            x = x0 + (x1 - x0) * column_index / columns + 6
            y = y0 + (y1 - y0) * row_index / rows + 20
            page.insert_text((x, y), value, fontsize=10)
    data = document.tobytes()
    document.close()
    return data


def _get_tables(client, doc_id):
    return client.get(f"/api/documents/{doc_id}/tables").json()["tables"]


def _table_chunks(client, doc_id):
    return [
        chunk
        for chunk in client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]
        if chunk["kind"] == "table"
    ]


def test_docx_table_is_persisted_and_queryable(client):
    doc_id = _upload(
        client,
        "sales.docx",
        _docx_with_table(),
        DOCX_MIME,
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    table = tables[0]
    assert table["row_count"] == 3
    assert table["column_count"] == 3
    assert table["cell_count"] == 9
    assert table["title"] == "Q1 results"

    detail = client.get(f"/api/documents/{doc_id}/tables/{table['id']}").json()
    assert detail["rows"] == [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    values = {cell["value"] for cell in detail["cells"]}
    assert {"Region", "Q1", "Q2", "North", "10", "20", "South", "30", "40"} <= values

    north = next(cell for cell in detail["cells"] if cell["value"] == "North")
    assert north["row_label"] == "North"
    assert north["column_header"] == "Region"
    header = next(cell for cell in detail["cells"] if cell["value"] == "Region")
    assert header["is_header"] is True

    table_chunks = _table_chunks(client, doc_id)
    assert len(table_chunks) == 1
    assert table_chunks[0]["table_id"] == table["id"]
    assert "North" in table_chunks[0]["text"]

    direct_cells = client.get(f"/api/tables/{table['id']}/cells").json()["cells"]
    assert len(direct_cells) == 9

    matches = client.get("/api/tables/search", params={"q": "North"}).json()["matches"]
    assert any(match["table_id"] == table["id"] and match["value"] == "North" for match in matches)

    header_matches = client.get("/api/tables/search", params={"q": "Q1"}).json()["matches"]
    assert any(match["column_header"] == "Q1" for match in header_matches)


def test_pptx_table_is_persisted_and_queryable(client):
    doc_id = _upload(
        client,
        "slides.pptx",
        _pptx_bytes_with_table(
            ["Region", "Q1", "Q2"],
            [
                ["North", "10", "20"],
                ["South", "30", "40"],
                ["East", "50", "60"],
            ],
        ),
        PPTX_MIME,
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    table = tables[0]
    assert table["row_count"] == 4
    assert table["column_count"] == 3
    assert table["cell_count"] == 12

    detail = client.get(f"/api/documents/{doc_id}/tables/{table['id']}").json()
    assert detail["rows"] == [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
        ["East", "50", "60"],
    ]
    assert all(
        cell["value"] in detail["rows"][cell["row_index"]][cell["column_index"]]
        for cell in detail["cells"]
    )

    table_chunks = _table_chunks(client, doc_id)
    assert len(table_chunks) == 1
    assert table_chunks[0]["table_id"] == table["id"]


def test_pptx_merged_cell_span_is_persisted(client):
    doc_id = _upload(
        client,
        "merged.pptx",
        _pptx_bytes_with_merged_header(),
        PPTX_MIME,
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    table = tables[0]
    assert (table["row_count"], table["column_count"]) == (4, 3)

    detail = client.get(f"/api/documents/{doc_id}/tables/{table['id']}").json()
    merged = next(
        cell for cell in detail["cells"] if cell["row_index"] == 0 and cell["column_index"] == 0
    )
    assert merged["value"] == "Region"
    assert merged["col_span"] == 2
    assert detail["rows"][0] == ["Region", "Region", "Q2"]
    assert detail["rows"][1] == ["North", "10", "20"]


def test_docx_horizontal_merge_span_is_persisted(client):
    doc_id = _upload(
        client,
        "merged.docx",
        _docx_with_merged_header(),
        DOCX_MIME,
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    table = _get_tables(client, doc_id)[0]
    detail = client.get(f"/api/documents/{doc_id}/tables/{table['id']}").json()
    merged = next(
        cell for cell in detail["cells"] if cell["row_index"] == 0 and cell["column_index"] == 0
    )
    assert merged["value"] == "Region"
    assert merged["col_span"] == 2
    assert detail["rows"][0] == ["Region", "Region", "Q2"]
    assert detail["rows"][1] == ["North", "10", "20"]


def test_markdown_table_is_persisted_and_queryable(client):
    content = (
        b"# Report\n\n"
        b"| Region | Q1 | Q2 |\n"
        b"|---|---|---|\n"
        b"| North | 10 | 20 |\n"
        b"| South | 30 | 40 |\n"
    )
    doc_id = _upload(client, "report.md", content, "text/markdown")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    table = tables[0]
    assert (table["row_count"], table["column_count"], table["cell_count"]) == (3, 3, 9)

    detail = client.get(f"/api/documents/{doc_id}/tables/{table['id']}").json()
    assert detail["rows"] == [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
    ]
    assert len(_table_chunks(client, doc_id)) == 1


def test_pdf_table_is_extracted_and_persisted(client):
    doc_id = _upload(client, "sales.pdf", _pdf_with_table(), "application/pdf")
    assert _wait_ready(client, doc_id, timeout=40)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    detail = client.get(f"/api/documents/{doc_id}/tables/{tables[0]['id']}").json()
    assert detail["rows"] == [
        ["Region", "Q1", "Q2"],
        ["North", "10", "20"],
        ["South", "30", "40"],
        ["East", "50", "60"],
    ]


def test_reprocess_replaces_table_rows(client):
    doc_id = _upload(client, "sales.docx", _docx_with_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"
    old_table = _get_tables(client, doc_id)[0]
    old_chunks = len(client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"])

    response = client.post(f"/api/documents/{doc_id}/reprocess")
    assert response.status_code == 200
    assert _wait_ready(client, doc_id)["status"] == "ready"

    tables = _get_tables(client, doc_id)
    assert len(tables) == 1
    assert tables[0]["cell_count"] == 9
    assert tables[0]["row_count"] == 3
    assert len(client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]) == old_chunks

    conn = connect()
    try:
        old_cells = conn.execute(
            "SELECT COUNT(*) FROM table_cells WHERE table_id = ?",
            (old_table["id"],),
        ).fetchone()[0]
        old_table_rows = conn.execute(
            "SELECT COUNT(*) FROM document_tables WHERE id = ?",
            (old_table["id"],),
        ).fetchone()[0]
    finally:
        conn.close()
    assert old_cells == 0
    assert old_table_rows == 0


def test_delete_removes_table_rows(client):
    doc_id = _upload(client, "sales.docx", _docx_with_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"
    table_id = _get_tables(client, doc_id)[0]["id"]

    response = client.delete(f"/api/documents/{doc_id}")
    assert response.status_code == 200

    conn = connect()
    try:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM table_cells WHERE table_id = ?", (table_id,)
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM document_tables WHERE id = ?", (table_id,)
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_search_exposes_chunk_kind(client):
    doc_id = _upload(client, "sales.docx", _docx_with_table(), DOCX_MIME)
    assert _wait_ready(client, doc_id)["status"] == "ready"

    results = client.get("/api/search", params={"q": "North", "limit": 10}).json()["results"]
    assert results
    assert any(row["chunk_kind"] == "table" for row in results)


def test_table_persistence_preserves_headers_and_spans(tmp_path):
    conn = connect(tmp_path / "tables.db")
    run_migrations(conn)
    try:
        document = create_document(conn, kind="pdf", title="t.pdf", path=str(tmp_path / "t.pdf"))
        table = Table(
            page_number=2,
            table_index=1,
            title="Sales",
            locator={"type": "pdf", "page": 2, "bbox": [0.0, 0.0, 1.0, 1.0]},
            header_rows=2,
            cells=[
                TableCell(
                    value="Q1",
                    row_index=0,
                    column_index=0,
                    is_header=True,
                    header_level=1,
                ),
                TableCell(
                    value="Region",
                    row_index=0,
                    column_index=1,
                    is_header=True,
                    header_level=1,
                ),
                TableCell(
                    value="Q2",
                    row_index=1,
                    column_index=0,
                    is_header=True,
                    header_level=2,
                ),
                TableCell(
                    value="Country",
                    row_index=1,
                    column_index=1,
                    is_header=True,
                    header_level=2,
                ),
                TableCell(
                    value="North",
                    row_index=2,
                    column_index=0,
                    row_label="North",
                    column_header="Q1 > Q2",
                    row_span=2,
                ),
                TableCell(
                    value="10",
                    row_index=2,
                    column_index=1,
                    row_label="North",
                    column_header="Region > Country",
                    col_span=2,
                ),
                TableCell(
                    value="20",
                    row_index=3,
                    column_index=1,
                    row_label="North",
                    column_header="Region > Country",
                ),
            ],
        )
        table_id = store_tables(conn, document_id=document["id"], tables=[table])[0]
        conn.commit()

        detail = get_table(conn, document["id"], table_id)
        assert detail is not None
        assert detail["header_rows"] == 2
        assert detail["rows"][2] == ["North", "10", "10"]
        assert detail["rows"][3] == ["North", "20", ""]

        merged_row = next(
            cell for cell in detail["cells"] if cell["row_index"] == 2 and cell["column_index"] == 0
        )
        merged_col = next(
            cell for cell in detail["cells"] if cell["row_index"] == 2 and cell["column_index"] == 1
        )
        assert merged_row["row_span"] == 2
        assert merged_col["col_span"] == 2
        assert all(cell["is_header"] for cell in detail["cells"][:4])
        assert {cell["header_level"] for cell in detail["cells"][:4]} == {1, 2}
    finally:
        conn.close()
