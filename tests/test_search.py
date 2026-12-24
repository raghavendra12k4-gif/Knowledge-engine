import json
import time

import pymupdf
import pytest

from app.core.db import connect


def _upload(client, name, content, mime="text/markdown"):
    response = client.post(
        "/api/documents/upload",
        files={"file": (name, content, mime)},
    )
    assert response.status_code == 200, response.text
    return response.json()["document"]["id"]


def _pdf_bytes(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def _wait_ready(client, doc_id, timeout=10):
    deadline = time.monotonic() + timeout
    document = None
    while time.monotonic() < deadline:
        document = client.get(f"/api/documents/{doc_id}").json()
        if document["status"] not in ("queued", "processing"):
            return document
        time.sleep(0.05)
    return document


def _wait_job(job_id, timeout=15):
    deadline = time.monotonic() + timeout
    conn = connect()
    try:
        while time.monotonic() < deadline:
            row = conn.execute(
                "SELECT status, result, error FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is not None and row["status"] in ("done", "failed"):
                if row["status"] == "failed":
                    raise AssertionError(f"job {job_id} failed: {row['error']}")
                return row
            time.sleep(0.05)
    finally:
        conn.close()
    raise AssertionError(f"job {job_id} did not finish in time")


def _search(client, **params):
    params.setdefault("limit", 10)
    response = client.get("/api/search", params=params)
    assert response.status_code == 200, response.text
    return response.json()


class _EmptyVectorStore:
    """Vector backend with no vectors, forcing single-channel (FTS) results."""

    def count(self) -> int:
        return 0

    def query(self, *args, **kwargs):
        return []


def test_single_channel_rank_one_survives_relevance_gate(client):
    from app.services import search as search_service
    from app.services.abstention import should_abstain
    from app.services.rag import _source_from_result

    doc_id = _upload(client, "single.md", b"zebra finch diet seeds\n")
    assert _wait_ready(client, doc_id, timeout=30)["status"] == "ready"

    conn = connect()
    try:
        data = search_service.search(
            conn, "zebra finch diet", limit=10, vector_store=_EmptyVectorStore()
        )
    finally:
        conn.close()

    top = data["results"][0]
    assert top["vector_rank"] is None
    assert top["sources"] == ["fts"]
    # Rank-one single-channel RRF: 1 / (60 + 1).
    assert top["score"] == pytest.approx(1 / 61)

    decision = should_abstain([_source_from_result(top, "S1")], query="zebra finch diet")
    assert decision.abstain is False
    assert decision.reason == "sufficient_evidence"


def test_hybrid_search_returns_rank_breakdown(client):
    doc_id = _upload(
        client,
        "quantum.md",
        b"# Quantum\n\nQuantum entanglement links particles.\n",
    )
    assert _wait_ready(client, doc_id)["status"] == "ready"

    data = _search(client, q="quantum entanglement", mode="hybrid")
    assert data["results"]
    top = data["results"][0]
    assert top["document_id"] == doc_id
    assert top["bm25_rank"] is not None
    assert top["vector_rank"] == 1
    assert top["bm25_score"] is not None
    assert top["vector_score"] is not None
    assert top["sources"] == ["fts", "vector"]
    assert "\ue000" in top["highlight"] and "\ue001" in top["highlight"]
    assert any("quantum" in row["matched_terms"] for row in data["results"])
    assert top["score"] > 0


def test_keyword_mode_finds_exact_token_without_vector_rank(client):
    doc_id = _upload(client, "token.md", b"The token X12345 is unique.\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    data = _search(client, q="X12345", mode="keyword")
    assert data["results"]
    top = data["results"][0]
    assert top["document_id"] == doc_id
    assert top["bm25_rank"] is not None
    assert top["vector_rank"] is None
    assert top["sources"] == ["fts"]
    assert "X12345" in top["text"]


def test_filters_kind_tag_and_date(client):
    alpha = _upload(client, "alpha.md", b"alpha project content\n")
    beta = _upload(
        client,
        "beta.pdf",
        _pdf_bytes("beta pdf content"),
        mime="application/pdf",
    )
    _wait_ready(client, alpha)
    _wait_ready(client, beta)

    conn = connect()
    try:
        conn.execute(
            "UPDATE documents SET tags = ?, created_at = ? WHERE id = ?",
            (json.dumps(["project"]), "2020-01-02T03:04:05+00:00", alpha),
        )
        conn.commit()
    finally:
        conn.close()

    tagged = _search(client, q="alpha", tag="project")
    assert [row["document_id"] for row in tagged["results"]] == [alpha]

    dated = _search(client, q="alpha", date="2020-01-02")
    assert [row["document_id"] for row in dated["results"]] == [alpha]

    assert _search(client, q="alpha", date="2099-01-01")["results"] == []
    assert [
        row["document_id"]
        for row in _search(client, q="beta", type="pdf")["results"]
    ] == [beta]
    assert _search(client, q="alpha", type="pdf")["results"] == []


def test_rebuild_picks_up_stale_chunk_and_is_idempotent(client, fake_embedding_stack):
    doc_id = _upload(client, "rebuild.md", b"rebuild me with orange banana\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    before = _search(client, q="violet cherry", mode="semantic")
    assert all("violet" not in row["text"] for row in before["results"])

    conn = connect()
    try:
        chunk = conn.execute(
            "SELECT id FROM chunks WHERE document_id = ? ORDER BY ordinal LIMIT 1",
            (doc_id,),
        ).fetchone()
        chunk_id = chunk["id"]
        conn.execute(
            "UPDATE chunks SET text = ?, embed_model = NULL WHERE id = ?",
            ("rebuild me with violet cherry", chunk_id),
        )
        conn.commit()
    finally:
        conn.close()

    job_id = client.post(
        "/api/embeddings/rebuild", json={"full": False}
    ).json()["job_id"]
    job = _wait_job(job_id)
    assert job["status"] == "done"
    result = json.loads(job["result"])
    assert result["embedded"] >= 1

    found = _search(client, q="violet cherry", mode="semantic")
    assert any(row["id"] == chunk_id for row in found["results"])
    assert any("violet" in row["text"] for row in found["results"])

    second = client.post(
        "/api/embeddings/rebuild", json={"full": False}
    ).json()["job_id"]
    second_job = _wait_job(second)
    assert json.loads(second_job["result"])["embedded"] == 0

    full_job = client.post(
        "/api/embeddings/rebuild", json={"full": True}
    ).json()["job_id"]
    full_result = json.loads(_wait_job(full_job)["result"])
    assert full_result["mode"] == "full"
    assert full_result["embedded"] >= 1


def test_correction_reembeds_chunk(client):
    doc_id = _upload(client, "correction.md", b"original zebra text\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        chunk_id = conn.execute(
            "SELECT id FROM chunks WHERE document_id = ? ORDER BY ordinal LIMIT 1",
            (doc_id,),
        ).fetchone()["id"]
    finally:
        conn.close()

    response = client.patch(
        f"/api/documents/{doc_id}/chunks/{chunk_id}/correction",
        json={"text": "corrected quantum text"},
    )
    assert response.status_code == 200

    corrected = _search(client, q="corrected quantum", mode="semantic")
    assert any(row["id"] == chunk_id for row in corrected["results"])

    stale = _search(client, q="original zebra", mode="semantic")
    stale_row = next((row for row in stale["results"] if row["id"] == chunk_id), None)
    assert stale_row is None or stale_row["vector_score"] < 0.5


def test_delete_removes_vectors(client, fake_embedding_stack):
    _store = fake_embedding_stack[1]
    doc_id = _upload(client, "delete me.md", b"delete unique zebra content\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"
    before = _store.count()
    assert before > 0

    response = client.delete(f"/api/documents/{doc_id}")
    assert response.status_code == 200
    assert _store.count() < before

    results = _search(client, q="delete unique zebra", mode="semantic")
    assert all(row["document_id"] != doc_id for row in results["results"])


def test_reprocess_reindexes_document(client):
    doc_id = _upload(client, "reprocess.md", b"reprocess stable content\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    retry = client.post(f"/api/documents/{doc_id}/reprocess")
    assert retry.status_code == 200
    assert _wait_ready(client, doc_id)["status"] == "ready"
    results = _search(client, q="reprocess stable", mode="semantic")
    assert any(row["document_id"] == doc_id for row in results["results"])


def test_empty_query_and_invalid_mode(client):
    assert _search(client, q="   ")["results"] == []
    assert client.get("/api/search", params={"q": "test", "mode": "bad"}).status_code == 422