import json
import time

from app.core.db import connect
from app.prompts.registry import get_prompt
from app.providers.llm.base import LLMResponse
from app.services.rag import (
    build_rag_context,
    lexical_reranker,
    render_context,
    rerank,
    rewrite_query,
    select_sources,
)


def _result(chunk_id, text, *, document_id=1, title="doc.pdf", score=1.0, page=1):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "title": title,
        "text": text,
        "score": score,
        "locator": {"type": "pdf", "document_id": document_id, "page": page},
        "page_start": page,
        "page_end": page,
        "heading_path": None,
        "confidence": 0.9,
        "flagged": False,
        "text_source": "native",
    }


class _FakeLLM:
    def __init__(self, query: str):
        self.query = query
        self.calls: list[dict] = []

    def generate(self, messages, *, system=None, schema=None):
        self.calls.append({"messages": messages, "system": system, "schema": schema})
        return LLMResponse(text=json.dumps({"query": self.query}), provider="fake", model="fake")


# --- pure context construction -------------------------------------------


def test_select_sources_numbers_dedupes_and_maps_chunks():
    results = [_result(1, "a"), _result(2, "b"), _result(1, "duplicate")]
    sources, dropped, truncated = select_sources(results, max_sources=8, token_budget=None)
    assert [s.chunk_id for s in sources] == [1, 2]
    assert [s.source_id for s in sources] == ["S1", "S2"]
    assert dropped == 1  # one duplicate
    assert truncated is False


def test_select_sources_cap():
    results = [_result(i, f"text {i}") for i in range(1, 11)]
    sources, dropped, truncated = select_sources(results, max_sources=3)
    assert len(sources) == 3
    assert dropped == 7
    assert truncated is True


def test_select_sources_budget():
    results = [_result(1, "x" * 100), _result(2, "y" * 100), _result(3, "z" * 100)]
    sources, dropped, truncated = select_sources(results, max_sources=8, token_budget=20)
    assert len(sources) == 1
    assert truncated is True


def test_select_sources_first_kept_when_budget_tiny():
    results = [_result(1, "x" * 500)]
    sources, dropped, truncated = select_sources(results, max_sources=8, token_budget=1)
    assert len(sources) == 1
    assert truncated is True


def test_render_context_format_and_mapping():
    source = _result(
        45,
        "Supervised learning uses labelled data.",
        document_id=3,
        title="Machine Learning.pdf",
    )
    source["page_start"] = 12
    from app.services.rag import _source_from_result

    rendered = render_context([_source_from_result(source, "S1")])
    assert "[S1]" in rendered
    assert "Document: Machine Learning.pdf" in rendered
    assert "Page: 12" in rendered
    assert "Chunk ID: 45" in rendered
    assert "Supervised learning uses labelled data." in rendered


# --- reranking -----------------------------------------------------------


def test_rerank_reorders_with_lexical():
    results = [
        _result(1, "zzz unrelated content"),
        _result(2, "alpha beta target phrase"),
        _result(3, "alpha target here"),
    ]
    reordered = rerank("alpha target", results, lexical_reranker)
    # most query-overlapping chunk first
    assert reordered[0]["chunk_id"] == 3
    # order is a permutation of the original
    assert {r["chunk_id"] for r in reordered} == {1, 2, 3}


def test_rerank_noop_when_none():
    results = [_result(1, "a"), _result(2, "b")]
    assert rerank("q", results, None) == results


# --- query rewriting -----------------------------------------------------


def test_rewrite_passthrough_without_llm():
    assert rewrite_query("what about its disadvantages?") == "what about its disadvantages?"


def test_rewrite_with_llm_and_schema():
    llm = _FakeLLM("What are the disadvantages of supervised learning?")
    out = rewrite_query("what about its disadvantages?", history="prior context", llm=llm)
    assert out == "What are the disadvantages of supervised learning?"
    assert llm.calls, "LLM should have been called"
    call = llm.calls[0]
    assert call["schema"] is not None, "rewrite should request structured JSON"
    assert "prior context" in call["messages"][0]["content"]


def test_rewrite_falls_back_on_error():
    class _Bad:
        def generate(self, *args, **kwargs):
            raise RuntimeError("provider down")

    assert rewrite_query("q", llm=_Bad()) == "q"


# --- end-to-end retrieval + context --------------------------------------


def _upload(client, name, content, mime="text/markdown"):
    response = client.post(
        "/api/documents/upload", files={"file": (name, content, mime)}
    )
    assert response.status_code == 200, response.text
    return response.json()["document"]["id"]


def _wait_ready(client, doc_id, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] not in ("queued", "processing"):
            return doc
        time.sleep(0.05)
    return client.get(f"/api/documents/{doc_id}").json()


def test_build_context_end_to_end(client):
    d1 = _upload(
        client, "ml.md", b"supervised learning uses labelled training data to predict outcomes\n"
    )
    d2 = _upload(
        client, "notes.md", b"unsupervised learning discovers structure in training data\n"
    )
    assert _wait_ready(client, d1)["status"] == "ready"
    assert _wait_ready(client, d2)["status"] == "ready"

    conn = connect()
    try:
        ctx = build_rag_context(
            conn, "training data learning structure", max_sources=8, token_budget=None
        )
    finally:
        conn.close()

    assert ctx.sources, "expected retrieved sources"
    assert ctx.context.startswith("[S1]")
    assert [s.source_id for s in ctx.sources] == [
        f"S{i}" for i in range(1, len(ctx.sources) + 1)
    ]
    # every source maps to a real chunk with a matching document
    conn = connect()
    try:
        for source in ctx.sources:
            row = conn.execute(
                "SELECT id, document_id FROM chunks WHERE id = ?", (source.chunk_id,)
            ).fetchone()
            assert row is not None, f"chunk {source.chunk_id} missing"
            assert row["document_id"] == source.document_id
            assert source.text  # non-empty content
    finally:
        conn.close()
    # multiple relevant documents included
    assert len({s.document_id for s in ctx.sources}) >= 2
    assert "training data" in ctx.context


def test_build_context_filters(client):
    doc_id = _upload(client, "alpha.md", b"alpha unique token zzz\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"

    conn = connect()
    try:
        conn.execute(
            "UPDATE documents SET tags = ? WHERE id = ?",
            (json.dumps(["project"]), doc_id),
        )
        conn.commit()
        tagged = build_rag_context(conn, "alpha zzz", tag="project", token_budget=None)
        assert any(s.document_id == doc_id for s in tagged.sources)
        excluded = build_rag_context(conn, "alpha zzz", tag="nope", token_budget=None)
        assert excluded.sources == []
    finally:
        conn.close()


def test_build_context_budget_truncates(client):
    for name in ("a.md", "b.md", "c.md"):
        doc_id = _upload(client, name, b"sharedterm " + b"padding padding padding padding " * 40)
        assert _wait_ready(client, doc_id)["status"] == "ready"
    conn = connect()
    try:
        ctx = build_rag_context(conn, "sharedterm", token_budget=20)
    finally:
        conn.close()
    assert ctx.truncated is True
    assert len(ctx.sources) < 3


def test_context_feeds_answer_prompt(client):
    doc_id = _upload(client, "ml.md", b"supervised learning uses labelled training data\n")
    assert _wait_ready(client, doc_id)["status"] == "ready"
    conn = connect()
    try:
        ctx = build_rag_context(
            conn, "supervised learning labelled training data", token_budget=None
        )
    finally:
        conn.close()

    prompt = get_prompt("rag.answer")
    user_prompt = prompt.build_prompt(context=ctx.context, question=ctx.rewritten_query)
    assert "[S1]" in user_prompt
    assert prompt.json_schema is not None
