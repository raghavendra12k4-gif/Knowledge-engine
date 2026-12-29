"""Tests for the abstention gate (A5.6 A)."""

from app.core.config import settings
from app.services.abstention import should_abstain
from app.services.rag import Source, _cell_to_candidate, _source_from_result
from app.services.table_retrieval import CellMatch


def _source(
    *,
    score,
    chunk_id=1,
    confidence=None,
    text_source="native",
    flagged=False,
    vector_score=None,
    matched_terms=None,
    retrieval_type=None,
    exact_match=False,
    kind="paragraph",
):
    return Source(
        source_id=f"S{chunk_id}",
        chunk_id=chunk_id,
        document_id=1,
        title="doc.pdf",
        locator={"type": "pdf", "document_id": 1, "page": 1},
        text="some evidence text",
        score=score,
        confidence=confidence,
        flagged=flagged,
        text_source=text_source,
        kind=kind,
        page_start=1,
        page_end=1,
        vector_score=vector_score,
        matched_terms=matched_terms if matched_terms is not None else [],
        retrieval_type=retrieval_type,
        exact_match=exact_match,
    )


def test_abstains_on_no_results():
    decision = should_abstain([], query="anything at all")
    assert decision.abstain is True
    assert decision.reason == "no_results"
    assert "I don't have enough information" in decision.missing_info
    assert decision.research_action is not None
    assert decision.research_action["label"] == "Research this on the web"
    assert decision.research_action["enabled"] is False
    assert decision.research_action["query"] == "anything at all"


def test_abstains_below_relevance_threshold():
    decision = should_abstain([_source(score=0.005)], query="quantum gravity")
    assert decision.abstain is True
    assert decision.reason == "below_threshold"
    assert decision.research_action["enabled"] is False


def test_answers_above_threshold():
    decision = should_abstain([_source(score=0.5, vector_score=0.8)], query="supervised learning")
    assert decision.abstain is False
    assert decision.reason == "sufficient_evidence"
    assert decision.research_action is None


def test_default_threshold_is_below_single_channel_rank_one_floor():
    # Hybrid RRF for a rank-one hit in one channel only is 1/(60+1) ~= 0.0164.
    # The old 0.02 default rejected exactly this; the default must sit below it.
    assert settings.abstention_min_relevance < 1 / 61


def test_does_not_abstain_on_single_channel_rank_one_rrf():
    decision = should_abstain(
        [_source(score=1 / 61, vector_score=0.8)],
        query="supervised learning",
    )
    assert decision.abstain is False
    assert decision.reason == "sufficient_evidence"
    assert decision.evidence_summary["top_score"] == 1 / 61


def test_abstains_low_confidence_ocr_only():
    decision = should_abstain(
        [_source(score=0.5, confidence=0.3, text_source="ocr", vector_score=0.8)],
        query="supervised learning",
    )
    assert decision.abstain is True
    assert decision.reason == "insufficient_evidence"
    assert "low-confidence" in decision.missing_info or "OCR" in decision.missing_info
    assert decision.evidence_summary["low_confidence_sources"] == 1


def test_ocr_without_confidence_is_not_usable():
    decision = should_abstain(
        [_source(score=0.5, confidence=None, text_source="ocr", vector_score=0.8)],
        query="supervised learning",
    )
    assert decision.abstain is True
    assert decision.reason == "insufficient_evidence"


def test_non_ocr_source_counts_as_confident():
    decision = should_abstain(
        [_source(score=0.5, confidence=None, text_source="native", vector_score=0.8)],
        query="supervised learning",
    )
    assert decision.abstain is False


def test_abstention_can_be_disabled():
    decision = should_abstain([], query="x", enabled=False)
    assert decision.abstain is False
    assert decision.reason == "disabled"


def test_exact_structured_match_passes_without_vector_or_coverage():
    decision = should_abstain(
        [
            _source(
                score=1.0,
                retrieval_type="structured_table",
                exact_match=True,
            )
        ],
        query="North Q1",
    )
    assert decision.abstain is False
    assert decision.reason == "sufficient_evidence"
    assert decision.evidence_summary["top_structured_score"] == 1.0


def test_fuzzy_structured_match_uses_separate_confidence_gate():
    decision = should_abstain(
        [
            _source(
                score=0.5,
                retrieval_type="structured_table",
                exact_match=False,
            )
        ],
        query="North Q3",
    )
    assert decision.abstain is True
    assert decision.reason == "below_threshold"
    assert decision.evidence_summary["top_structured_score"] == 0.5
    assert decision.evidence_summary["top_structured_exact"] is False

    accepted = should_abstain(
        [
            _source(
                score=0.8,
                retrieval_type="structured_table",
                exact_match=False,
            )
        ],
        query="North Q3",
    )
    assert accepted.abstain is False
    assert accepted.evidence_summary["top_structured_score"] == 0.8


def test_table_chunk_without_structured_metadata_uses_vector_gate():
    # A table chunk returned by normal search is not the same evidence as a
    # deterministic cell lookup and must not bypass the relevance gate.
    decision = should_abstain(
        [_source(score=1.0, kind="table", vector_score=0.0, matched_terms=[])],
        query="North Q1",
    )
    assert decision.abstain is True
    assert decision.reason == "below_threshold"


def test_structured_cell_candidate_exposes_structured_evidence():
    match = CellMatch(
        table_id=7,
        document_id=1,
        document_title="sales.docx",
        table_title="Quarterly Sales",
        page_number=1,
        table_index=0,
        row_index=1,
        column_index=1,
        value="10",
        row_label="North",
        column_header="Q1",
        score=1.0,
        locator={"type": "docx", "document_id": 1},
    )
    source = _source_from_result(_cell_to_candidate(match), "S1")
    assert source.retrieval_type == "structured_table"
    assert source.exact_match is True
    assert source.chunk_id is None
    assert source.table_id == 7
    assert source.row_index == 1
    assert source.column_index == 1
    assert source.vector_score is None
    assert source.matched_terms == []
    assert source.table_title == "Quarterly Sales"
    assert source.row_label == "North"
    assert source.column_header == "Q1"
    assert source.value == "10"
    assert source.text == "North | Q1 | 10"
