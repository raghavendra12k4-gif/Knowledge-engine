"""Abstention: decide when the system should not answer (A5.6 A).

A knowledge engine must be comfortable saying "I don't have enough information
in your documents to answer that reliably" instead of guessing.

Retrieval scores from A4 (RRF: ``1 / (60 + rank)``) are ranking scores, not
calibrated probabilities, so this module applies a configurable relevance gate
rather than interpreting a raw score as confidence.  The default threshold is
kept below the rank-one single-channel RRF floor (``1/61 ~= 0.0164``) so a strong
single-channel hit is not auto-abstained; threshold calibration against an
evaluation set is deferred to Stage C1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.services.rag import Source
from app.services.search import _STOPWORDS, _TOKEN_RE

_STRUCTURED_RETRIEVAL = "structured_table"


def _meaningful_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOPWORDS]


def _structured_score(sources: list[Source]) -> tuple[float | None, bool]:
    """Confidence and exactness of the best structured table match, if any.

    Table cells are resolved by deterministic row-label/column-header matching,
    so they are not vector-search results and must not be scored as such.
    """
    matches = [
        source
        for source in sources
        if source.retrieval_type == _STRUCTURED_RETRIEVAL
    ]
    if not matches:
        return None, False
    best = max(
        matches,
        key=lambda source: source.score if source.score is not None else (source.confidence or 0.0),
    )
    score = best.score if best.score is not None else (best.confidence or 0.0)
    return float(score), bool(best.exact_match)


@dataclass(frozen=True)
class AbstentionDecision:
    """Outcome of the abstention check."""

    abstain: bool
    """True when the system should refuse to answer."""

    reason: str
    """Machine-readable reason (no_results, below_threshold,
    insufficient_evidence, sufficient_evidence, disabled)."""

    missing_info: str
    """Human-readable explanation shown to the user when abstaining."""

    research_action: dict[str, str] | None
    """``Research this on the web`` action placeholder (Part B wires it up)."""

    evidence_summary: dict[str, Any]
    """Diagnostics about what was retrieved (for telemetry / the UI)."""


def _source_confidence(source: Source) -> float:
    """Best-known confidence for a source; non-OCR text counts as fully confident."""
    if source.confidence is not None:
        return float(source.confidence)
    if source.text_source != "ocr":
        return 1.0
    return 0.0


def should_abstain(
    sources: list[Source],
    *,
    query: str,
    enabled: bool | None = None,
) -> AbstentionDecision:
    """Decide whether the retrieved evidence is sufficient to answer *query*.

    Checks, in order:

    1. Empty retrieval results -> abstain.
    2. Top source below the relevance gate -> abstain.
    3. Fewer than the minimum number of usable (high-confidence) sources ->
       abstain.
    4. Otherwise -> answer.
    """
    enabled = settings.abstention_enabled if enabled is None else enabled

    evidence: dict[str, Any] = {
        "retrieved": len(sources),
        "top_score": sources[0].score if sources else 0.0,
        "min_sources": settings.abstention_min_sources,
    }

    research_action = {
        "label": "Research this on the web",
        "action": "research_web",
        "enabled": False,  # placeholder until Part B exists
        "query": query,
    }

    def _abstain(reason: str, missing_info: str) -> AbstentionDecision:
        research_action["enabled"] = False
        evidence["reason"] = reason
        return AbstentionDecision(
            abstain=True,
            reason=reason,
            missing_info=missing_info,
            research_action=research_action,
            evidence_summary=evidence,
        )

    if not enabled:
        return AbstentionDecision(
            abstain=False,
            reason="disabled",
            missing_info="",
            research_action=None,
            evidence_summary=evidence,
        )

    # 1. Empty retrieval results: nothing to ground an answer in.
    if not sources:
        return _abstain(
            "no_results",
            "I don't have enough information in your documents to answer that reliably. "
            "No relevant chunks were found for your question.",
        )

    # 2. Relevance gate: need vector similarity OR keyword coverage.
    top_vector = max((source.vector_score or 0.0) for source in sources)
    query_terms = _meaningful_tokens(query)
    query_terms = _meaningful_tokens(query)
    query_term_count = len(query_terms)
    if query_term_count > 0:
        top_coverage = max(
            (len(source.matched_terms) / query_term_count for source in sources),
            default=0.0,
        )
    else:
        top_coverage = 0.0

    evidence["top_vector"] = top_vector if sources else 0.0
    evidence["top_coverage"] = top_coverage if sources else 0.0
    top_structured_score, top_structured_exact = _structured_score(sources)
    evidence["top_structured_score"] = top_structured_score
    evidence["top_structured_exact"] = top_structured_exact
    evidence["min_vector_similarity"] = settings.abstention_min_vector_similarity
    evidence["min_keyword_coverage"] = settings.abstention_min_keyword_coverage

    if top_structured_score is not None:
        # Deterministic structured matches are evaluated on their own confidence,
        # not on vector similarity or keyword coverage from other result types.
        threshold = (
            settings.abstention_min_keyword_coverage
            if top_structured_exact
            else settings.abstention_min_structured_fuzzy_similarity
        )
        if top_structured_score < threshold:
            return _abstain(
                "below_threshold",
                "I don't have enough information in your documents to answer that reliably. "
                "The best structured table match is not closely related to your question.",
            )
    elif (
        top_vector < settings.abstention_min_vector_similarity
        and top_coverage < settings.abstention_min_keyword_coverage
    ):
        return _abstain(
            "below_threshold",
            "I don't have enough information in your documents to answer that reliably. "
            "The best match in your notes is not closely related to your question.",
        )

    # 3. Minimum evidence requirement: enough usable sources.
    if settings.abstention_require_high_confidence:
        usable = [
            source
            for source in sources
            if _source_confidence(source) >= settings.abstention_min_confidence
        ]
    else:
        usable = list(sources)
    evidence["usable_sources"] = len(usable)
    evidence["low_confidence_sources"] = len(sources) - len(usable)

    if len(usable) < settings.abstention_min_sources:
        low_detail = ""
        if settings.abstention_require_high_confidence and evidence["low_confidence_sources"]:
            low_detail = (
                " The sources that were found are low-confidence OCR or handwriting "
                "extractions, so they cannot be relied on as evidence."
            )
        return _abstain(
            "insufficient_evidence",
            "I don't have enough information in your documents to answer that reliably."
            + low_detail,
        )

    return AbstentionDecision(
        abstain=False,
        reason="sufficient_evidence",
        missing_info="",
        research_action=None,
        evidence_summary=evidence,
    )
