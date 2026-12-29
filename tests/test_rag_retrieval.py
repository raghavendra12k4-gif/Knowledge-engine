import json
import time

from app.core.db import connect
from app.prompts.registry import get_prompt
from app.providers.llm.base import LLMResponse
from app.services.rag import (
    RAGContext,
    _cell_to_candidate,
    _source_from_result,
    build_rag_context,
    lexical_reranker,
    render_context,
    rerank,
    rewrite_query,
    select_sources,
)
from app.services.table_retrieval import CellMatch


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


def _table_cell_candidate(
    *,
    table_id: int,
    row_index: int,
    column_index: int,
    value: str,
    row_label: str,
    column_header: str,
    document_id: int = 1,
    table_title: str = "Sales",
):
    return _cell_to_candidate(
        CellMatch(
            table_id=table_id,
            document_id=document_id,
            document_title="sales.docx",
            table_title=table_title,
            page_number=1,
            table_index=0,
            row_index=row_index,
            column_index=column_index,
            value=value,
            row_label=row_label,
            column_header=column_header,
            score=1.0,
            locator={"type": "docx", "document_id": document_id},
        )
    )


def test_select_sources_keeps_multiple_cells_from_same_table():
    results = [
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=1,
            value="10",
            row_label="North",
            column_header="Q1",
        ),
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=2,
            value="20",
            row_label="North",
            column_header="Q2",
        ),
    ]
    sources, dropped, truncated = select_sources(
        results, max_sources=8, token_budget=None
    )
    assert [source.value for source in sources] == ["10", "20"]
    assert all(source.chunk_id is None for source in sources)
    assert len(
        {(source.table_id, source.row_index, source.column_index) for source in sources}
    ) == 2
    assert dropped == 0
    assert truncated is False


def test_select_sources_dedupes_identical_table_cells():
    result = _table_cell_candidate(
        table_id=5,
        row_index=1,
        column_index=1,
        value="10",
        row_label="North",
        column_header="Q1",
    )
    sources, dropped, _ = select_sources(
        [result, dict(result)], max_sources=8, token_budget=None
    )
    assert len(sources) == 1
    assert dropped == 1


def test_table_cell_identity_does_not_collide_with_chunk_ids():
    results = [
        _result(5, "chunk text"),
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=1,
            value="10",
            row_label="North",
            column_header="Q1",
        ),
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=2,
            value="20",
            row_label="North",
            column_header="Q2",
        ),
    ]
    sources, dropped, _ = select_sources(results, max_sources=8, token_budget=None)
    assert [source.chunk_id for source in sources] == [5, None, None]
    assert [source.text for source in sources] == [
        "chunk text",
        "North | Q1 | 10",
        "North | Q2 | 20",
    ]
    assert dropped == 0


def test_source_map_uses_table_cell_identity():
    results = [
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=1,
            value="10",
            row_label="North",
            column_header="Q1",
        ),
        _table_cell_candidate(
            table_id=5,
            row_index=1,
            column_index=2,
            value="20",
            row_label="North",
            column_header="Q2",
        ),
    ]
    sources, _, _ = select_sources(results, max_sources=8, token_budget=None)
    context = RAGContext(query="q", rewritten_query="q", context="", sources=sources)
    mapping = context.source_map()
    assert mapping["S1"]["chunk_id"] is None
    assert mapping["S1"]["table_id"] == 5
    assert mapping["S1"]["row_index"] == 1
    assert mapping["S1"]["column_index"] == 1
    assert mapping["S2"]["chunk_id"] is None
    assert mapping["S2"]["row_index"] == 1
    assert mapping["S2"]["column_index"] == 2


def test_render_context_includes_structured_cell_context():
    match = CellMatch(
        table_id=7,
        document_id=1,
        document_title="sales.docx",
        table_title="Quarterly Sales",
        page_number=1,
        table_index=0,
        row_index=1,
        column_index=1,
        value="20",
        row_label="North",
        column_header="Q2",
        score=1.0,
        locator={"type": "docx", "document_id": 1},
    )
    source = _source_from_result(_cell_to_candidate(match), "S1")
    rendered = render_context([source])
    assert "Document: sales.docx" in rendered
    assert "Table: Quarterly Sales" in rendered
    assert "Row: North" in rendered
    assert "Column: Q2" in rendered
    assert "Value: 20" in rendered
    assert "Evidence:" in rendered
    assert "North | Q2 | 20" in rendered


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
            if source.chunk_id is not None:
                row = conn.execute(
                    "SELECT id, document_id FROM chunks WHERE id = ?",
                    (source.chunk_id,),
                ).fetchone()
                assert row is not None, f"chunk {source.chunk_id} missing"
                assert row["document_id"] == source.document_id
            else:
                row = conn.execute(
                    "SELECT table_id FROM table_cells "
                    "WHERE table_id = ? AND row_index = ? AND column_index = ?",
                    (source.table_id, source.row_index, source.column_index),
                ).fetchone()
                assert row is not None, (
                    f"table cell {source.table_id}/{source.row_index}/"
                    f"{source.column_index} missing"
                )
                assert row["table_id"] == source.table_id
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
