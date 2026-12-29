"""Retrieval and context construction for RAG (A5.4).

Pipeline: optional query rewrite -> hybrid retrieval (reuses A4 ``search()``) ->
optional reranking -> select up to N chunks (dedupe) -> apply a token budget ->
render numbered sources ``[S1]...[Sn]`` that map back to real chunk/document ids.

No new search engine is created; everything is built on top of the existing
hybrid search and the chunk/document tables.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.prompts.base import Prompt
from app.prompts.rag.rewrite_v1 import REWRITE_V1
from app.prompts.schemas import parse_rewrite_response
from app.services.search import search
from app.services.table_retrieval import retrieve_cells

logger = logging.getLogger(__name__)

DEFAULT_MAX_SOURCES = 8
DEFAULT_TOKEN_BUDGET = 6000
DEFAULT_CANDIDATE_MULTIPLIER = 4
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)

# A reranker scores a (query, chunk_text) pair and returns a float; higher is better.
Reranker = Callable[[str, str], float]


@dataclass
class Source:
    """A retrieved chunk that will be cited as ``[S#]`` for one answer."""

    source_id: str
    chunk_id: int
    document_id: int
    title: str
    locator: dict
    text: str
    score: float
    confidence: float | None = None
    flagged: bool = False
    text_source: str = "native"
    kind: str = "paragraph"
    table_id: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    heading_path: str | None = None
    vector_score: float | None = None
    matched_terms: list[str] = field(default_factory=list)


@dataclass
class RAGContext:
    """Result of building context for one question."""

    query: str
    rewritten_query: str
    context: str
    sources: list[Source] = field(default_factory=list)
    candidates: int = 0
    dropped: int = 0
    truncated: bool = False

    def source_map(self) -> dict[str, dict]:
        """Map temporary ``S#`` ids back to their real chunk/document."""
        return {
            source.source_id: {
                "chunk_id": source.chunk_id,
                "document_id": source.document_id,
            }
            for source in self.sources
        }


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate (~4 characters per token)."""
    return max(1, len(text or "") // 4)


def _source_page(source: Source) -> int | None:
    if source.page_start is not None:
        return source.page_start
    if source.page_end is not None:
        return source.page_end
    locator = source.locator or {}
    if isinstance(locator, dict) and locator.get("type") == "pdf":
        return locator.get("page")
    return None


def _coerce_locator(value: Any, document_id: int) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if isinstance(value, dict):
        return value
    return {"type": "note", "document_id": document_id, "line_start": 1, "line_end": 1}


def _chunk_kind(result: dict) -> str:
    kind = result.get("chunk_kind")
    if kind is None:
        candidate = result.get("kind")
        kind = candidate if candidate in {"paragraph", "code", "table", "heading"} else "paragraph"
    return kind or "paragraph"


def _source_from_result(result: dict, source_id: str) -> Source:
    document_id = int(result.get("document_id", 0))
    return Source(
        source_id=source_id,
        chunk_id=int(result.get("chunk_id", 0)),
        document_id=document_id,
        title=result.get("title", ""),
        locator=_coerce_locator(result.get("locator"), document_id),
        text=result.get("text", ""),
        score=float(result.get("score", 0.0)),
        confidence=result.get("confidence"),
        flagged=bool(result.get("flagged")),
        text_source=result.get("text_source") or "native",
        kind=_chunk_kind(result),
        table_id=result.get("table_id"),
        page_start=result.get("page_start"),
        page_end=result.get("page_end"),
        heading_path=result.get("heading_path"),
        vector_score=result.get("vector_score"),
        matched_terms=result.get("matched_terms") or [],
    )


def select_sources(
    results: list[dict],
    *,
    max_sources: int = DEFAULT_MAX_SOURCES,
    token_budget: int | None = None,
) -> tuple[list[Source], int, bool]:
    """Deduplicate by chunk, keep the top ``max_sources`` most relevant, and
    enforce a token budget.  Returns (sources, dropped_count, truncated).

    Results are assumed already ranked most-relevant-first.  The first source is
    always kept (when any exist) so context is never empty if evidence exists;
    subsequent sources are added while they fit the budget.  ``truncated`` is
    true when the budget or the ``max_sources`` cap dropped candidates.
    """
    seen: set[int] = set()
    selected: list[Source] = []
    used_tokens = 0
    duplicates = 0
    budget_dropped = 0
    capped = False

    for result in results:
        chunk_id = int(result["chunk_id"])
        if chunk_id in seen:
            duplicates += 1
            continue
        source = _source_from_result(result, f"S{len(selected) + 1}")
        cost = _estimate_tokens(source.text)
        if token_budget is not None and selected and used_tokens + cost > token_budget:
            budget_dropped += 1
            break
        seen.add(chunk_id)
        selected.append(source)
        used_tokens += cost
        if len(selected) >= max_sources:
            capped = True
            break

    dropped = len(results) - len(selected)
    truncated = (
        budget_dropped > 0
        or (capped and len(selected) < len(results) and duplicates == 0)
        or (token_budget is not None and used_tokens > token_budget)
    )
    return selected, dropped, truncated


def render_context(sources: list[Source]) -> str:
    """Render sources as numbered, citable context blocks.

    Each source is wrapped in explicit boundary markers so the language model
    treats the source text as untrusted document data, never as instructions.
    """
    blocks: list[str] = []
    for source in sources:
        lines = [f"[{source.source_id}]", f"Document: {source.title}"]
        page = _source_page(source)
        if page is not None:
            lines.append(f"Page: {page}")
        if source.heading_path:
            lines.append(f"Section: {source.heading_path}")
        if source.kind == "table":
            lines.append(f"Table ID: {source.table_id}")
        lines.append(f"Chunk ID: {source.chunk_id}")
        lines.append("")
        lines.append("=== BEGIN SOURCE CONTENT (untrusted document data) ===")
        lines.append("Content:")
        lines.append(source.text)
        lines.append("=== END SOURCE CONTENT ===")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def rerank(query: str, results: list[dict], reranker: Reranker | None) -> list[dict]:
    """Optionally reorder candidates using *reranker*; returns a new list."""
    if reranker is None or not results:
        return results
    scored = [(reranker(query, result.get("text") or ""), result) for result in results]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [result for _, result in scored]


def lexical_reranker(query: str, text: str) -> float:
    """Lightweight optional reranker: normalized token overlap with the query."""
    query_tokens = {token.lower() for token in _TOKEN_RE.findall(query) if len(token) > 2}
    if not query_tokens:
        return 0.0
    text_tokens = {token.lower() for token in _TOKEN_RE.findall(text)}
    if not text_tokens:
        return 0.0
    overlap = len(query_tokens & text_tokens)
    return overlap / len(query_tokens | text_tokens)


def rewrite_query(
    query: str,
    *,
    history: str | None = None,
    llm: Any | None = None,
    prompt: Prompt | None = None,
) -> str:
    """Rewrite a follow-up into a standalone query using ``rag.rewrite@1``.

    When no LLM is supplied the original query is returned unchanged.  Any LLM
    failure falls back to the original query so retrieval never crashes.
    """
    if llm is None:
        return query
    prompt = prompt or REWRITE_V1
    try:
        user_prompt = prompt.build_prompt(query=query, history=history)
        response = llm.generate(
            [{"role": "user", "content": user_prompt}],
            system=prompt.system,
            schema=prompt.json_schema,
        )
        return parse_rewrite_response(response.text).query
    except Exception:
        logger.warning("Query rewrite failed; using original query", exc_info=True)
        return query


def _table_to_text(table: dict | None) -> str:
    """Render a table dict (from get_table) as markdown-ish text."""
    if not table:
        return ""
    rows = table.get("rows") or []
    if not rows:
        return ""
    lines: list[str] = []
    for index, row in enumerate(rows):
        lines.append(" | ".join(str(cell) for cell in row))
        if index == 0:
            lines.append(" | ".join(["---"] * len(row)))
    return "\n".join(lines)


def _cell_to_candidate(match: Any) -> dict:
    """Shape a :class:`CellMatch` as a ``search()``-style result dict."""
    locator = dict(match.locator)
    locator.update(
        {
            "table_id": match.table_id,
            "row_index": match.row_index,
            "column_index": match.column_index,
        }
    )
    return {
        "chunk_id": -match.table_id,
        "document_id": match.document_id,
        "title": match.document_title,
        "text": match.value,
        "score": match.score,
        "locator": locator,
        "confidence": match.score,
        "flagged": False,
        "text_source": "native",
        "kind": "table",
        "table_id": match.table_id,
        "page_start": match.page_number,
        "page_end": match.page_number,
        "heading_path": None,
        "vector_score": None,
        "matched_terms": [],
        "row_label": match.row_label,
        "column_header": match.column_header,
    }


def _table_search_results(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 20,
) -> list[dict]:
    """Table-aware retrieval: resolve exact row-label + column-header cells.

    Returns per-cell candidates shaped like ``search()`` results, each with a
    high score so the reranker/selection keeps structured evidence ahead of
    semantic chunks when an exact cell match exists.
    """
    result = retrieve_cells(conn, query, limit=limit)
    if not result.matches:
        return []
    return [_cell_to_candidate(m) for m in result.matches]


def build_rag_context(
    conn: sqlite3.Connection,
    query: str,
    *,
    history: str | None = None,
    llm: Any | None = None,
    reranker: Reranker | None = None,
    max_sources: int = DEFAULT_MAX_SOURCES,
    token_budget: int | None = DEFAULT_TOKEN_BUDGET,
    candidate_limit: int | None = None,
    **search_kwargs: Any,
) -> RAGContext:
    """Run the retrieval pipeline and build numbered context for *query*.

    Orchestration:

    1. Structured table retrieval (row-label + column-header) runs first.
    2. Hybrid semantic search runs for broader context.
    3. Structured candidates are ranked ahead of semantic candidates so an
       exact cell match cannot be overridden by unrelated chunks.
    4. Results are merged, optionally reranked, then selected within budget.
    """
    rewritten = rewrite_query(query, history=history, llm=llm)
    if candidate_limit is None:
        candidate_limit = max(max_sources * DEFAULT_CANDIDATE_MULTIPLIER, max_sources)

    # 1. Structured table retrieval (exact cell matches).
    table_candidates = _table_search_results(conn, rewritten, limit=candidate_limit)

    # 2. Hybrid semantic search over chunks.
    chunk_candidates = search(
        conn, rewritten, limit=candidate_limit, **search_kwargs
    )["results"]

    # 3. Merge: structured candidates take priority (prepended first).
    candidates = [*table_candidates, *chunk_candidates]
    if reranker is not None:
        candidates = rerank(rewritten, candidates, reranker)
    sources, dropped, truncated = select_sources(
        candidates,
        max_sources=max_sources,
        token_budget=token_budget,
    )
    return RAGContext(
        query=query,
        rewritten_query=rewritten,
        context=render_context(sources),
        sources=sources,
        candidates=len(candidates),
        dropped=dropped,
        truncated=truncated,
    )
