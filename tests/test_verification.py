import pytest

from app.prompts.schemas import AnswerResponse, Claim
from app.services.verification import (
    QUOTE_THRESHOLD,
    VerificationStatus,
    verify_answer,
    verify_claim,
    verify_quote,
)

SOURCES = {
    "S1": "Supervised learning uses labelled training data to predict outcomes.",
    "S2": "The model was trained using labelled images.",
    "S3": "Unsupervised learning discovers hidden structure in data.",
}


def test_quote_threshold_constant():
    assert QUOTE_THRESHOLD == 0.85


def test_normalization_soft_hyphen_and_quotes():
    # soft hyphen removed
    assert verify_quote("cooperate", "co\u00adoperate").verified
    # curly apostrophe unified
    assert verify_quote("don't stop", "don\u2019t stop").verified
    # en-dash unified with hyphen
    assert verify_quote("well-known fact", "well\u2013known fact").verified


def test_normalization_line_break_hyphenation():
    assert verify_quote("example", "exam-\nple").verified


def test_quote_exact():
    result = verify_quote("Supervised learning uses labelled training data", SOURCES["S1"])
    assert result.verified
    assert result.method == "exact"
    assert result.score == 1.0


def test_quote_fuzzy_above_threshold():
    # 15 unique words, one altered -> ~0.857 bigram Dice (>= 0.85) but not exact.
    words = [f"word{i}" for i in range(15)]
    source = " ".join(words)
    quote_words = words.copy()
    quote_words[7] = "changedword"
    quote = " ".join(quote_words)
    result = verify_quote(quote, source)
    # recompute expected: 12 of 14 bigrams match -> 24/28
    assert result.score == pytest.approx(24 / 28, abs=1e-3)
    assert result.verified
    assert result.method == "fuzzy"


def test_quote_below_threshold_not_verified():
    words = [f"word{i}" for i in range(15)]
    source = " ".join(words)
    quote_words = words.copy()
    quote_words[7] = "changedword"
    quote_words[10] = "otherword"
    result = verify_quote(" ".join(quote_words), source)
    assert not result.verified
    assert result.method is None
    assert result.score < QUOTE_THRESHOLD


def test_quote_fabricated_not_verified():
    result = verify_quote("a completely fabricated quotation that appears nowhere", SOURCES["S1"])
    assert not result.verified


def test_quote_empty():
    assert not verify_quote("   ", SOURCES["S1"]).verified


def test_claim_supported_with_verified_quote():
    result = verify_claim(
        "Supervised learning uses labelled training data",
        SOURCES,
        source_ids=["S1"],
        quote="Supervised learning uses labelled training data",
    )
    assert result.status is VerificationStatus.SUPPORTED
    assert result.quote_verified is True
    assert result.quote_method == "exact"
    assert result.coverage == 1.0
    assert not result.contradiction


def test_claim_fabricated_quote_unsupported():
    result = verify_claim(
        "Supervised learning uses labelled training data",
        SOURCES,
        source_ids=["S1"],
        quote="this exact sentence was never written anywhere",
    )
    assert result.status is VerificationStatus.UNSUPPORTED
    assert "quotation not found" in result.reason
    assert result.quote_verified is False


def test_claim_contradiction_unsupported():
    result = verify_claim(
        "The model was trained using unlabelled images",
        {"S2": "The model was trained using labelled images."},
        source_ids=["S2"],
    )
    assert result.status is VerificationStatus.UNSUPPORTED
    assert result.contradiction is True
    assert "contradicts" in result.reason


def test_claim_no_quote_but_lexically_consistent_is_partial():
    result = verify_claim(
        "Supervised learning uses labelled training data",
        SOURCES,
        source_ids=["S1"],
    )
    assert result.status is VerificationStatus.PARTIAL
    assert result.quote_verified is None
    assert "no quote" in result.reason


def test_claim_low_coverage_unverified():
    result = verify_claim(
        "The dog ran in the park",
        {"S1": "Supervised learning uses labelled training data to predict outcomes."},
        source_ids=["S1"],
    )
    assert result.status is VerificationStatus.UNVERIFIED
    assert result.coverage < 0.4


def test_claim_unknown_source_id_rejected():
    result = verify_claim(
        "Some claim",
        SOURCES,
        source_ids=["S1", "S99"],
    )
    assert result.status is VerificationStatus.UNSUPPORTED
    assert "unknown source id" in result.reason
    assert "S99" in result.reason


def test_claim_no_sources_unverified():
    result = verify_claim("A claim with no citation", SOURCES, source_ids=[])
    assert result.status is VerificationStatus.UNVERIFIED
    assert "no sources" in result.reason


def _answer(*claims) -> AnswerResponse:
    return AnswerResponse(
        answer_markdown=" ".join(c.text for c in claims),
        claims=list(claims),
        missing_info="",
        confidence=0.9,
    )


def test_verify_answer_mixed_and_record():
    answer = _answer(
        Claim(
            text="Supervised learning uses labelled training data",
            source_ids=["S1"],
            quote="Supervised learning uses labelled training data",
        ),
        Claim(
            text="Supervised learning uses labelled training data",
            source_ids=["S1"],
            quote="fabricated quote that is not in the source",
        ),
        Claim(
            text="The model was trained using unlabelled images",
            source_ids=["S2"],
        ),
    )
    report = verify_answer(answer, SOURCES, policy="mark")
    statuses = [r.status for r in report.results]
    assert statuses == [
        VerificationStatus.SUPPORTED,
        VerificationStatus.UNSUPPORTED,
        VerificationStatus.UNSUPPORTED,
    ]
    # marked: unsupported kept but flagged
    assert len(report.marked_claims) == 2
    assert report.removed_claims == []
    assert len(report.kept_claims) == 3
    # reasons recorded
    assert any("quotation not found" in r.reason for r in report.results)
    assert any("contradicts" in r.reason for r in report.results)
    # serializable record
    record = report.to_dict()
    assert record["status_counts"]["supported"] == 1
    assert len(record["claims"]) == 3
    for r in record["claims"]:
        assert "status" in r and "reason" in r and "action" in r


def test_verify_answer_remove_policy_drops_unsupported():
    answer = _answer(
        Claim(
            text="Supervised learning uses labelled training data",
            source_ids=["S1"],
            quote="Supervised learning uses labelled training data",
        ),
        Claim(
            text="Supervised learning uses labelled training data",
            source_ids=["S1"],
            quote="fabricated quote that is not in the source",
        ),
    )
    report = verify_answer(answer, SOURCES, policy="remove")
    assert len(report.kept_claims) == 1
    assert len(report.removed_claims) == 1
    applied = report.apply_policy()
    assert applied["policy"] == "remove"
    assert len(applied["claims"]) == 1
    assert len(applied["removed"]) == 1


def test_verify_answer_mark_policy_keeps_all_marked():
    answer = _answer(
        Claim(
            text="Supervised learning uses labelled training data",
            source_ids=["S1"],
            quote="Supervised learning uses labelled training data",
        ),
        Claim(text="The dog ran in the park", source_ids=["S1"]),
    )
    report = verify_answer(answer, SOURCES, policy="mark")
    applied = report.apply_policy()
    assert applied["policy"] == "mark"
    assert len(applied["claims"]) == 2  # all kept, with statuses
    assert len(applied["removed"]) == 0
    assert any(r["action"] == "kept" for r in applied["claims"])
    assert all(r["status"] in {s.value for s in VerificationStatus} for r in applied["claims"])


def test_claim_with_quote_parses_backward_compatible():
    # A claim without a quote still validates (optional field), and with one too.
    a = Claim.model_validate({"text": "t", "source_ids": ["S1"]})
    assert a.quote is None
    b = Claim.model_validate({"text": "t", "source_ids": ["S1"], "quote": "q"})
    assert b.quote == "q"


def _mixed_answer(markdown: str) -> AnswerResponse:
    return AnswerResponse(
        answer_markdown=markdown,
        claims=[
            Claim(
                text="Supervised learning uses labelled training data",
                source_ids=["S1"],
                quote="Supervised learning uses labelled training data",
            ),
            Claim(
                text="The model is made of cheese",
                source_ids=["S2"],
                quote="a fabricated quote that is not in the source",
            ),
        ],
        missing_info="",
        confidence=0.9,
    )


def test_mark_policy_rebuilds_markdown_from_claims_only():
    answer = _mixed_answer(
        "Supervised learning uses labelled training data. "
        "The model is made of cheese. "
        "This sentence exists only in markdown."
    )
    report = verify_answer(answer, SOURCES, policy="mark")
    applied = report.apply_policy()

    assert applied["answer_markdown"] == report.final_answer_markdown
    assert "Supervised learning uses labelled training data" in applied["answer_markdown"]
    assert "The model is made of cheese" in applied["answer_markdown"]
    # Statements not backed by a claim never reach the display, even when marked.
    assert "This sentence exists only in markdown" not in applied["answer_markdown"]
    assert applied["counts"]["marked"] == 1
    assert applied["counts"]["removed"] == 0


def test_remove_policy_rebuilds_markdown_and_drops_unsupported():
    answer = _mixed_answer(
        "Supervised learning uses labelled training data. "
        "The model is made of cheese. "
        "This sentence exists only in markdown."
    )
    report = verify_answer(answer, SOURCES, policy="remove")
    applied = report.apply_policy()

    assert "The model is made of cheese" not in applied["answer_markdown"]
    assert "This sentence exists only in markdown" not in applied["answer_markdown"]
    assert "Supervised learning uses labelled training data" in applied["answer_markdown"]
    # Citations for surviving claims are restored.
    assert applied["answer_markdown"].endswith("[S1]")
    assert applied["counts"]["removed"] == 1
    assert applied["counts"]["kept"] == 1
    # The model's original text is preserved for audit, not displayed.
    assert applied["source_answer_markdown"] == answer.answer_markdown
    assert applied["final_answer_markdown"] == applied["answer_markdown"]


def test_to_dict_exposes_final_markdown_and_counts():
    report = verify_answer(_mixed_answer("ignored"), SOURCES, policy="remove")
    record = report.to_dict()
    assert record["final_answer_markdown"] == report.final_answer_markdown
    assert record["source_answer_markdown"] == "ignored"
    assert record["counts"] == {"kept": 1, "removed": 1, "marked": 0}
