import io
import time
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument


def _wait_done(client, doc_id, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] not in ("queued", "processing"):
            return doc
        time.sleep(0.1)
    return client.get(f"/api/documents/{doc_id}").json()


def _docx_bytes(paragraphs):
    document = DocxDocument()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_bytes(text="Hello PDF comment", pages=1):
    document = pymupdf.open()
    for page in range(pages):
        document.new_page().insert_text((72, 72), f"{text} page {page + 1}")
    return document.tobytes()


def test_docx_paragraph_edit_reindexes(client):
    upload = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "notes.docx",
                _docx_bytes(["First line", "Second line"]),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload.status_code == 200, upload.text
    doc_id = upload.json()["document"]["id"]
    doc = _wait_done(client, doc_id)
    assert doc["status"] == "ready"

    paragraphs = client.get(f"/api/documents/{doc_id}/docx/paragraphs").json()
    assert paragraphs["paragraphs"] == ["First line", "Second line"]

    updated = client.patch(
        f"/api/documents/{doc_id}/docx",
        json={"paragraphs": ["First line edited", "Second line"]},
    )
    assert updated.status_code == 200, updated.text

    doc = _wait_done(client, doc_id)
    assert doc["status"] == "ready"
    docx_path = Path(doc["path"])
    saved = DocxDocument(docx_path)
    assert saved.paragraphs[0].text == "First line edited"
    assert saved.paragraphs[1].text == "Second line"

    chunks = client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]
    assert any("First line edited" in chunk["text"] for chunk in chunks)


def test_pdf_comments_roundtrip(client):
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("scan.pdf", _pdf_bytes(), "application/pdf")},
    )
    assert upload.status_code == 200, upload.text
    doc_id = upload.json()["document"]["id"]
    assert _wait_done(client, doc_id)["status"] == "ready"

    added = client.post(
        f"/api/documents/{doc_id}/comments",
        json={"page": 1, "text": "Verify this figure"},
    )
    assert added.status_code == 200, added.text
    assert added.json()["comment"]["page"] == 1

    data = client.get(f"/api/documents/{doc_id}/comments").json()
    assert any(comment["text"] == "Verify this figure" for comment in data["comments"])

    assert client.delete(f"/api/documents/{doc_id}/comments").status_code == 200
    assert client.get(f"/api/documents/{doc_id}/comments").json()["comments"] == []