"""Ask pipeline: memory, retrieval, abstention, generation, verification (A5.6).

One ask turn:

  1. Ensure a conversation exists and save the user message.
  2. Load the last N messages as bounded conversation memory.
  3. Rewrite the follow-up into a standalone query (``rag.rewrite@1``).
  4. Retrieve hybrid candidates and build numbered context.
  5. Abstention check: empty results, relevance gate, minimum evidence,
     low-confidence OCR sources.
  6. Generate a structured, verified answer from the sources only
     (``rag.answer@1``).
  7. Save both messages and stream the answer over SSE.

Previous answers are passed to the model as conversation context only; every
factual claim must be backed by freshly retrieved chunks.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Generator
from typing import Any

from app.core.config import settings
from app.prompts.registry import get_prompt
from app.prompts.schemas import (
    SchemaValidationError,
    build_answer_payload,
    parse_answer_response,
)
from app.providers.llm.base import (
    LLMInvalidResponse,
    LLMProviderError,
    LLMRateLimitError,
    LLMUnavailableError,
)
from app.providers.llm.factory import get_llm_provider
from app.services import conversations as conversation_service
from app.services.abstention import AbstentionDecision, should_abstain
from app.services.memory import build_conversation_history, fetch_recent_messages
from app.services.rag import RAGContext, build_rag_context, lexical_reranker
from app.services.tracing import trace
from app.services.verification import verify_answer

logger = logging.getLogger(__name__)

# Maximum accepted question length.  Protects against excessively long inputs
# that would balloon the context window and provider cost.
MAX_QUESTION_LENGTH = 4000

# Retry policy for transient provider failures (rate limits, timeouts).
_MAX_RETRIES = 2
_RETRY_BACKOFF = 1.0


def _event(kind: str, data: dict[str, Any] | None = None) -> str:
    """One SSE line."""
    payload = {"type": kind, **(data or {})}
    return f"data: {json.dumps(payload)}\n\n"


def _retry_generate(llm, messages, *, system=None, schema=None) -> Any:
    """Call ``llm.generate`` with bounded retries on transient failures.

    Retries on :class:`LLMRateLimitError` and :class:`LLMUnavailableError`
    (which includes timeouts).  Other errors (invalid input, invalid response)
    are raised immediately.
    """
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return llm.generate(messages, system=system, schema=schema)
        except (LLMRateLimitError, LLMUnavailableError) as exc:
            last_error = exc
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF * (attempt + 1))
                continue
            raise
        except (LLMInvalidResponse, LLMProviderError):
            raise
    # Unreachable, but keeps type checkers happy.
    raise last_error  # type: ignore[misc]


def _chunk_text(text: str, size: int = 16) -> Generator[str, None, None]:
    for i in range(0, len(text), size):
        yield text[i : i + size]


def _source_payload(source) -> dict[str, Any]:
    return {
        "source_id": source.source_id,
        "chunk_id": source.chunk_id,
        "document_id": source.document_id,
        "title": source.title,
        "locator": source.locator,
        "page_start": source.page_start,
        "page_end": source.page_end,
        "heading_path": source.heading_path,
        "text_source": source.text_source,
        "flagged": source.flagged,
        "confidence": source.confidence,
        "score": source.score,
        "kind": source.kind,
        "table_id": source.table_id,
        "row_index": source.row_index,
        "column_index": source.column_index,
        "table_title": source.table_title,
        "row_label": source.row_label,
        "column_header": source.column_header,
        "value": source.value,
        "retrieval_type": source.retrieval_type,
        "exact_match": source.exact_match,
    }


def stream_ask(
    conn: sqlite3.Connection,
    conversation_id: int | None,
    question: str,
    *,
    token_chunk_size: int = 16,
    token_delay: float = 0.0,
    llm: Any | None = None,
) -> Generator[str, None, None]:
    """Stream one ask turn as SSE ``data: ...`` lines.

    Events are emitted in this order:

    ``started`` → ``retrieval`` → ``sources`` → [``token`` deltas] →
    ``verification`` → ``completed``.

    When abstention triggers the order is ``started`` → ``retrieval`` →
    ``sources`` → ``abstained`` → ``completed``.
    """
    question = (question or "").strip()
    if not question:
        yield _event("error", {"message": "question is required"})
        yield _event("completed", {})
        return
    if len(question) > MAX_QUESTION_LENGTH:
        yield _event(
            "error",
            {
                "message": (
                    f"Question is too long ({len(question)} characters). "
                    f"Maximum is {MAX_QUESTION_LENGTH}."
                )
            },
        )
        yield _event("completed", {})
        return

    try:
        return (yield from _run_turn(
            conn, conversation_id, question,
            token_chunk_size=token_chunk_size,
            token_delay=token_delay,
            llm=llm,
        ))
    except Exception:  # pragma: no cover - defensive outer net
        logger.exception("Ask turn failed unexpectedly")
        yield _event("error", {"message": "internal error while processing your question"})
        yield _event("completed", {})


def _run_turn(
    conn: sqlite3.Connection,
    conversation_id: int | None,
    question: str,
    *,
    token_chunk_size: int = 16,
    token_delay: float = 0.0,
    llm: Any | None = None,
) -> Generator[str, None, None]:
    # Resolve the provider once so we can record model info in traces.
    llm = llm or get_llm_provider()
    provider_name = llm.name
    model_name = llm.model

    # Outer trace for the whole ask turn.
    chunk_ids: list[int] = []
    assistant_message_id: int | None = None
    sources_payload: list[dict[str, Any]] = []

    with trace(
        conn,
        "answer",
        conversation_id=conversation_id,
        prompt_ref="rag.answer@1",
        model=f"{provider_name}/{model_name}",
        chunk_ids=chunk_ids,
        payload={"question_length": len(question)},
    ) as turn_span:
        # 1. Conversation: create one titled from the question when missing.
        if conversation_id is None:
            title = question[:60] + ("…" if len(question) > 60 else "")
            conv = conversation_service.create_conversation(conn, title=title)
            conversation_id = int(conv["id"])
            turn_span.set(conversation_id=conversation_id)
        elif conversation_service.get_conversation(conn, conversation_id) is None:
            yield _event("error", {"message": "conversation not found"})
            yield _event("completed", {})
            return

        yield _event("started", {"conversation_id": conversation_id})

        # 2. Memory: previous turns only — history never contains the question
        #    being answered right now, so fetch before saving the user message.
        history_messages = fetch_recent_messages(
            conn, conversation_id, limit=settings.memory_max_messages
        )
        history_text = build_conversation_history(history_messages)

        # 3. Save the user message so both turns of this exchange persist.
        conversation_service.save_user_message(conn, conversation_id, question)

        # 4. Rewrite the follow-up into a standalone, self-contained query.
        yield _event("retrieval", {"phase": "rewrite", "query": question})
        with trace(
            conn,
            "rewrite",
            conversation_id=conversation_id,
            prompt_ref="rag.rewrite@1",
            model=f"{provider_name}/{model_name}",
            chunk_ids=[],
            payload={"original_query": question},
        ) as rewrite_span:
            ctx: RAGContext = build_rag_context(
                conn,
                question,
                history=history_text,
                llm=llm,
                reranker=lexical_reranker,
                max_sources=8,
                token_budget=6000,
            )
        rewrite_span.set(
            duration_ms=rewrite_span.duration_ms or 0,
            payload={
                "original_query": question,
                "rewritten_query": ctx.rewritten_query,
                "candidates": ctx.candidates,
                "selected": len(ctx.sources),
                "dropped": ctx.dropped,
                "truncated": ctx.truncated,
            },
        )

        yield _event("retrieval", {"phase": "retrieve", "query": ctx.rewritten_query})

        sources_payload = [_source_payload(source) for source in ctx.sources]
        chunk_ids = [
            source.chunk_id for source in ctx.sources if source.chunk_id is not None
        ]
        turn_span.set(chunk_ids=chunk_ids)
        yield _event("sources", {"sources": sources_payload})

        if ctx.table_ambiguity:
            ambiguity_matches = ctx.table_ambiguity.get("matches") or []
            choices = []
            seen: set[tuple[Any, ...]] = set()
            for match in ambiguity_matches:
                choice_key = (
                    match.get("document_id"),
                    match.get("table_id"),
                    match.get("row_index"),
                    match.get("column_index"),
                )
                if choice_key in seen:
                    continue
                seen.add(choice_key)
                label = " | ".join(
                    str(match.get(field))
                    for field in ("title", "row_label", "column_header", "value")
                    if match.get(field) not in (None, "")
                )
                if label:
                    choices.append(label)
            missing_info = (
                "I found conflicting table values for this question. "
                "Please specify which document or table you mean."
            )
            if choices:
                missing_info += " Candidates: " + "; ".join(choices[:8]) + "."
            evidence = {
                "reason": "ambiguous_table",
                "ambiguity_type": ctx.table_ambiguity.get("type"),
                "ambiguity_reason": ctx.table_ambiguity.get("reason"),
                "candidate_count": len(ambiguity_matches),
            }
            assistant_message = conversation_service.save_assistant_message(
                conn,
                conversation_id,
                missing_info,
                answer={
                    "kind": "abstention",
                    "reason": "ambiguous_table",
                    "missing_info": missing_info,
                    "evidence": evidence,
                    "research_action": None,
                    "table_ambiguity": ctx.table_ambiguity,
                },
            )
            assistant_message_id = int(assistant_message["id"])
            turn_span.set(
                message_id=assistant_message_id,
                payload={"abstained": True, "reason": "ambiguous_table", "evidence": evidence},
            )
            yield _event(
                "abstained",
                {
                    "message_id": assistant_message_id,
                    "missing_info": missing_info,
                    "reason": "ambiguous_table",
                    "research_action": None,
                    "evidence": evidence,
                    "table_ambiguity": ctx.table_ambiguity,
                },
            )
            yield _event("completed", {})
            return

        # 5. Abstention: refuse to answer when evidence is missing or weak.
        decision: AbstentionDecision = should_abstain(
            ctx.sources, query=ctx.rewritten_query or question
        )
        if decision.abstain:
            assistant_message = conversation_service.save_assistant_message(
                conn,
                conversation_id,
                decision.missing_info,
                answer={
                    "kind": "abstention",
                    "reason": decision.reason,
                    "missing_info": decision.missing_info,
                    "evidence": decision.evidence_summary,
                    "research_action": decision.research_action,
                },
            )
            assistant_message_id = int(assistant_message["id"])
            turn_span.set(
                message_id=assistant_message_id,
                payload={
                    "abstained": True,
                    "reason": decision.reason,
                    "evidence": decision.evidence_summary,
                },
            )
            yield _event(
                "abstained",
                {
                    "message_id": assistant_message_id,
                    "missing_info": decision.missing_info,
                    "reason": decision.reason,
                    "research_action": decision.research_action,
                    "evidence": decision.evidence_summary,
                },
            )
            yield _event("completed", {})
            return

        # 6. Generate a structured answer from the retrieved evidence only.
        prompt = get_prompt("rag.answer")
        user_prompt = prompt.build_prompt(
            context=ctx.context,
            question=ctx.rewritten_query or question,
            history=history_text,
        )
        try:
            with trace(
                conn,
                "generate",
                conversation_id=conversation_id,
                message_id=None,
                prompt_ref=prompt.ref,
                model=f"{provider_name}/{model_name}",
                chunk_ids=chunk_ids,
                payload={"prompt_tokens_estimate": len(user_prompt) // 4},
            ) as gen_span:
                response = _retry_generate(
                    llm,
                    [{"role": "user", "content": user_prompt}],
                    system=prompt.system,
                    schema=prompt.json_schema,
                )
            gen_span.set(
                tokens_in=response.usage.get("prompt_tokens") if response.usage else None,
                tokens_out=response.usage.get("completion_tokens") if response.usage else None,
                payload={
                    "provider": response.provider,
                    "model": response.model,
                },
            )
        except LLMProviderError as exc:
            logger.warning("LLM generation failed: %s", exc)
            turn_span.set(error=str(exc))
            refusal = (
                "I couldn't generate an answer right now (the language model is "
                "unavailable). Try again later."
            )
            conversation_service.save_assistant_message(
                conn, conversation_id, refusal,
                answer={"kind": "error", "reason": "llm_unavailable", "missing_info": refusal},
            )
            yield _event(
                "error",
                {"missing_info": refusal, "reason": "llm_unavailable"},
            )
            yield _event("completed", {})
            return

        try:
            answer = parse_answer_response(
                response.text,
                valid_source_ids={source.source_id for source in ctx.sources},
            )
        except SchemaValidationError as exc:
            logger.warning("LLM answer failed schema validation: %s", exc)
            turn_span.set(error="schema validation failed")
            refusal = (
                "I don't have enough information in your documents to answer that "
                "reliably. The model returned an answer I could not validate against "
                "the retrieved sources."
            )
            conversation_service.save_assistant_message(
                conn, conversation_id, refusal,
                answer={
                    "kind": "abstention",
                    "reason": "invalid_response",
                    "missing_info": refusal,
                },
            )
            yield _event(
                "abstained",
                {"missing_info": refusal, "reason": "invalid_response"},
            )
            yield _event("completed", {})
            return

        source_texts = {source.source_id: source.text for source in ctx.sources}
        verification = verify_answer(answer, source_texts, policy="remove")
        if not verification.kept_claims:
            refusal = (
                "I couldn't verify any part of that answer against the cited sources, "
                "so I won't present it. Try rephrasing your question or uploading the "
                "relevant documents."
            )
            conversation_service.save_assistant_message(
                conn,
                conversation_id,
                refusal,
                answer={
                    "kind": "abstention",
                    "reason": "no_verified_claims",
                    "missing_info": refusal,
                    "evidence": [],
                },
            )
            yield _event(
                "abstained",
                {"missing_info": refusal, "reason": "no_verified_claims"},
            )
            yield _event("completed", {})
            return
        final_markdown = verification.final_answer_markdown
        display_answer = answer.model_copy(update={"answer_markdown": final_markdown})
        payload = build_answer_payload(display_answer, prompt.ref)
        payload["verification"] = verification.to_dict()
        # Persist the sources with the answer so citations in past turns stay
        # clickable when the conversation history is reloaded.
        payload["sources"] = sources_payload

        assistant_message = conversation_service.save_assistant_message(
            conn, conversation_id, final_markdown, answer=payload
        )
        assistant_message_id = int(assistant_message["id"])

        with trace(
            conn,
            "verify",
            conversation_id=conversation_id,
            message_id=assistant_message_id,
            prompt_ref=prompt.ref,
            model=f"{provider_name}/{model_name}",
            chunk_ids=chunk_ids,
            payload={
                "status_counts": verification.statuses,
                "removed_claims": [r.to_dict() for r in verification.removed_claims],
            },
        ):
            pass

        turn_span.set(
            message_id=assistant_message_id,
            payload={
                "abstained": False,
                "confidence": answer.confidence,
                "missing_info": answer.missing_info,
                "claims": len(answer.claims),
                "verification": verification.statuses,
            },
        )

        yield _event(
            "verification",
            {
                "message_id": assistant_message_id,
                "status_counts": verification.statuses,
                "removed": [r.to_dict() for r in verification.removed_claims],
            },
        )

        # 7. Stream the verified answer text, then the final validated structured answer.
        for chunk in _chunk_text(final_markdown, token_chunk_size):
            yield _event("token", {"delta": chunk})
            if token_delay:
                time.sleep(token_delay)
        yield _event(
            "completed",
            {
                "message_id": assistant_message_id,
                "answer": payload,
                "verification": verification.to_dict(),
                "sources": sources_payload,
                "rewritten_query": ctx.rewritten_query,
            },
        )
