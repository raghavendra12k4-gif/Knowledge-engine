"""Citation and claim verification (A5.5).

Two independent layers:

1. **Quote verification** - does the quoted text actually appear in the cited
   source?  Pure function (:func:`verify_quote`) implementing the spec 5.5
   algorithm: normalize, exact substring, else sliding-window word-bigram Dice
   (accept >= 0.85), else unverified.

2. **Claim-support verification** - does the source actually support the claim,
   as opposed to merely containing the words?  Deterministic lexical checks
   (token coverage) plus a conservative negation/contradiction heuristic.  Lexical
   overlap alone cannot prove truth, so a claim is only marked *supported* when a
   verified quote plus strong lexical agreement agree; otherwise it is partially
   supported / unverified / unsupported.

Unsupported claims are marked or removed via a policy, and every decision records
a reason and a machine-readable record (:meth:`VerificationReport.to_dict`).

The displayed answer is rebuilt from the claims that survive the policy, so it
contains only statements the verifier actually saw.  This is a lexical heuristic,
not semantic entailment: coverage and negation checks are useful filters, but
they do not prove a claim is true.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.prompts.schemas import AnswerResponse

QUOTE_THRESHOLD = 0.85

# Negation prefixes used for a conservative contradiction heuristic.  If a claim
# asserts the negated form of a concept the source asserts (and does not also
# assert the positive form), the claim is treated as contradictory.
_NEGATION_PREFIXES = ("un", "non", "dis", "anti", "mis")
_NEGATION_WORDS = {"not", "no", "never", "cannot", "without", "n't"}


def _has_negation(text: str) -> bool:
    """Return True if *text* contains a negation marker."""
    norm = _normalize_text(text or "")
    for word in norm.split():
        if word in _NEGATION_WORDS:
            return True
        if "n't" in word:
            return True
    for neg in ("not", "no", "never", "cannot", "without"):
        if re.search(rf"\b{re.escape(neg)}\b", norm):
            return True
    return "n't" in norm

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "it",
    "this",
    "that",
    "these",
    "those",
    "can",
    "may",
    "might",
    "must",
    "should",
    "will",
    "would",
    "could",
    "do",
    "does",
    "did",
    "has",
    "have",
    "had",
    "but",
    "if",
    "then",
    "than",
    "so",
    "we",
    "you",
    "they",
    "our",
    "their",
    "its",
    "about",
    "into",
    "over",
    "after",
    "before",
    "using",
    "used",
}


class VerificationStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partially supported"
    UNVERIFIED = "unverified"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class QuoteResult:
    """Outcome of verifying a quotation against a source text."""

    verified: bool
    score: float
    method: str | None  # "exact" | "fuzzy" | None
    reason: str


@dataclass
class ClaimVerification:
    """Verification outcome for a single claim."""

    index: int
    claim_text: str
    source_ids: list[str]
    quote: str | None
    status: VerificationStatus
    quote_verified: bool | None  # None when no quote was provided
    quote_score: float
    quote_method: str | None
    coverage: float
    contradiction: bool
    reason: str
    action: str = "kept"  # kept | removed | marked

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "claim_text": self.claim_text,
            "source_ids": self.source_ids,
            "quote": self.quote,
            "status": self.status.value,
            "quote_verified": self.quote_verified,
            "quote_score": self.quote_score,
            "quote_method": self.quote_method,
            "coverage": self.coverage,
            "contradiction": self.contradiction,
            "reason": self.reason,
            "action": self.action,
        }


def _render_claim(claim_text: str, source_ids: list[str]) -> str:
    """Render one claim as display text, ensuring its sources are cited."""
    text = claim_text.strip()
    missing = [sid for sid in source_ids if f"[{sid}]" not in text]
    if missing:
        text = f"{text} " + " ".join(f"[{sid}]" for sid in missing)
    return text


@dataclass
class VerificationReport:
    """Verification results for every claim in an answer."""

    results: list[ClaimVerification]
    answer_markdown: str
    confidence: float
    missing_info: str
    policy: str = "mark"

    @property
    def kept_claims(self) -> list[ClaimVerification]:
        return [r for r in self.results if r.action != "removed"]

    @property
    def removed_claims(self) -> list[ClaimVerification]:
        return [r for r in self.results if r.action == "removed"]

    @property
    def marked_claims(self) -> list[ClaimVerification]:
        return [r for r in self.results if r.action == "marked"]

    @property
    def statuses(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.status.value] = counts.get(result.status.value, 0) + 1
        return counts

    @property
    def action_counts(self) -> dict[str, int]:
        return {
            "kept": len(self.kept_claims),
            "removed": len(self.removed_claims),
            "marked": len(self.marked_claims),
        }

    @property
    def final_answer_markdown(self) -> str:
        """The answer shown to the user, rebuilt from claims surviving the policy.

        Under ``remove`` only claims that passed are shown; under ``mark`` every
        claim is kept and its status remains available in :attr:`results`.
        Rebuilding (rather than trusting ``answer_markdown``) guarantees the
        displayed text is composed entirely of verified or kept claims.
        """
        kept = self.kept_claims
        return "\n\n".join(_render_claim(r.claim_text, r.source_ids) for r in kept)

    def apply_policy(self) -> dict[str, Any]:
        """Return a serializable answer respecting the policy.

        ``remove`` drops unsupported claims; ``mark`` keeps them but flags each
        with its verification status/action so the UI can clearly mark them.
        ``answer_markdown`` is the final displayed text rebuilt from surviving
        claims; ``source_answer_markdown`` preserves the model's original text
        for audit.
        """
        if self.policy == "remove":
            kept = [r for r in self.results if r.action != "removed"]
            removed = [r for r in self.results if r.action == "removed"]
        else:  # mark
            kept = list(self.results)
            removed = []
        final_markdown = self.final_answer_markdown
        return {
            "policy": self.policy,
            "answer_markdown": final_markdown,
            "source_answer_markdown": self.answer_markdown,
            "final_answer_markdown": final_markdown,
            "confidence": self.confidence,
            "missing_info": self.missing_info,
            "counts": self.action_counts,
            "claims": [r.to_dict() for r in kept],
            "removed": [r.to_dict() for r in removed],
        }

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable record of the whole verification (for storage/telemetry)."""
        return {
            "policy": self.policy,
            "answer_markdown": self.final_answer_markdown,
            "source_answer_markdown": self.answer_markdown,
            "final_answer_markdown": self.final_answer_markdown,
            "confidence": self.confidence,
            "missing_info": self.missing_info,
            "status_counts": self.statuses,
            "counts": self.action_counts,
            "claims": [r.to_dict() for r in self.results],
        }


def _normalize_text(text: str) -> str:
    """Normalize for quote matching (spec 5.5 step 1).

    Lowercase, remove soft hyphens, join line-break hyphenations, unify quotes
    and dashes, and collapse whitespace.
    """
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # join line-break hyphenation
    text = text.lower()
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
    )
    return re.sub(r"\s+", " ", text).strip()


def _bigrams(words: list[str]) -> set[tuple[str, str]]:
    return {(words[i], words[i + 1]) for i in range(len(words) - 1)}


def _dice(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    intersection = len(a & b)
    return (2.0 * intersection) / (len(a) + len(b))


def verify_quote(quote: str, source_text: str) -> QuoteResult:
    """Verify that *quote* appears in *source_text* (spec 5.5).

    Exact substring first; otherwise sliding-window word-bigram Dice with a
    0.85 threshold.  Pure function.
    """
    quote_norm = _normalize_text(quote or "")
    source_norm = _normalize_text(source_text or "")
    if not quote_norm:
        return QuoteResult(verified=False, score=0.0, method=None, reason="empty quote")
    if quote_norm in source_norm:
        return QuoteResult(verified=True, score=1.0, method="exact", reason="exact substring match")

    quote_words = quote_norm.split()
    source_words = source_norm.split()
    if not quote_words or not source_words:
        return QuoteResult(verified=False, score=0.0, method=None, reason="empty text")

    if len(quote_words) == 1:
        # Single token: exact substring already failed, so require word equality.
        found = quote_words[0] in source_words
        return QuoteResult(
            verified=found,
            score=1.0 if found else 0.0,
            method="exact" if found else None,
            reason="single-token word match" if found else "token not found",
        )

    quote_bigrams = _bigrams(quote_words)
    best = 0.0
    if len(quote_words) <= len(source_words):
        for start in range(len(source_words) - len(quote_words) + 1):
            window = source_words[start : start + len(quote_words)]
            best = max(best, _dice(quote_bigrams, _bigrams(window)))

    verified = best >= QUOTE_THRESHOLD
    if verified:
        return QuoteResult(
            verified=True,
            score=round(best, 4),
            method="fuzzy",
            reason=f"fuzzy match score {best:.3f} >= {QUOTE_THRESHOLD}",
        )
    return QuoteResult(
        verified=False,
        score=round(best, 4),
        method=None,
        reason=f"best fuzzy score {best:.3f} < {QUOTE_THRESHOLD}",
    )


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", _normalize_text(text))
    return {token for token in tokens if len(token) > 2 and token not in _STOPWORDS}


def _sentence_split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text or "") if s.strip()]


def _best_sentence(claim_text: str, source_text: str) -> str:
    """Pick the source sentence sharing the most content words with the claim."""
    sentences = _sentence_split(source_text)
    if not sentences:
        return source_text or ""
    claim_tokens = _content_tokens(claim_text)
    best_score = -1
    best_sentence = source_text or ""
    for sent in sentences:
        sent_tokens = _content_tokens(sent)
        overlap = len(claim_tokens & sent_tokens)
        if overlap > best_score:
            best_score = overlap
            best_sentence = sent
    return best_sentence


def _negated_base(token: str) -> str | None:
    for prefix in _NEGATION_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix) :]
    return None


def _has_contradiction(claim_tokens: set[str], source_tokens: set[str]) -> bool:
    """Conservative negation check: the claim negates a concept the source asserts."""
    for token in claim_tokens:
        base = _negated_base(token)
        if base and base in source_tokens and base not in claim_tokens:
            return True
    return False


def _lexical_support(claim_text: str, source_text: str) -> tuple[float, bool]:
    """Return (coverage, contradiction) for a claim against a source."""
    claim_tokens = _content_tokens(claim_text)
    source_tokens = _content_tokens(source_text)
    if not claim_tokens:
        return 0.0, _has_contradiction(claim_tokens, source_tokens)
    coverage = len(claim_tokens & source_tokens) / len(claim_tokens)
    contradiction = _has_contradiction(claim_tokens, source_tokens)
    return coverage, contradiction


def _verify_claim(
    index: int,
    claim_text: str,
    source_ids: list[str],
    quote: str | None,
    source_texts: dict[str, str],
) -> ClaimVerification:
    missing = [sid for sid in source_ids if sid not in source_texts]
    if missing:
        return ClaimVerification(
            index=index,
            claim_text=claim_text,
            source_ids=source_ids,
            quote=quote,
            status=VerificationStatus.UNSUPPORTED,
            quote_verified=None,
            quote_score=0.0,
            quote_method=None,
            coverage=0.0,
            contradiction=False,
            reason=f"unknown source id(s): {', '.join(missing)}",
        )
    if not source_ids:
        return ClaimVerification(
            index=index,
            claim_text=claim_text,
            source_ids=source_ids,
            quote=quote,
            status=VerificationStatus.UNVERIFIED,
            quote_verified=None,
            quote_score=0.0,
            quote_method=None,
            coverage=0.0,
            contradiction=False,
            reason="claim cites no sources",
        )

    texts = [source_texts[sid] for sid in source_ids]
    quote = quote.strip() if quote else None
    if quote:
        quote_results = [verify_quote(quote, text) for text in texts]
        best = max(quote_results, key=lambda result: result.score)
        quote_verified = best.verified
        quote_score = best.score
        quote_method = best.method if quote_verified else None
    else:
        quote_verified = None
        quote_score = 0.0
        quote_method = None

    supports = [_lexical_support(claim_text, text) for text in texts]
    coverage = max(support[0] for support in supports)
    contradiction = any(support[1] for support in supports)

    # Negation mismatch: pick the single best sentence across all cited sources,
    # then check negation once (so one unrelated source can't flip the verdict).
    claim_tokens = _content_tokens(claim_text)
    best_src = ""
    best_overlap = -1
    for text in texts:
        for sent in _sentence_split(text):
            sent_tokens = _content_tokens(sent)
            overlap = len(claim_tokens & sent_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_src = sent
    if best_src and _has_negation(claim_text) != _has_negation(best_src):
        contradiction = True

    if contradiction:
        status = VerificationStatus.UNSUPPORTED
        reason = "claim contradicts the cited source (negated term)"
    elif quote is not None and not quote_verified:
        status = VerificationStatus.UNSUPPORTED
        reason = "quotation not found in the cited source (fabricated?)"
    elif quote_verified and coverage >= 0.8:
        status = VerificationStatus.SUPPORTED
        reason = "quotation verified and claim lexically supported"
    elif quote is None and coverage >= 0.8:
        status = VerificationStatus.PARTIAL
        reason = "lexically consistent but no quote provided to verify"
    elif coverage >= 0.4:
        status = VerificationStatus.PARTIAL
        reason = "partial lexical overlap with the cited source"
    else:
        status = VerificationStatus.UNVERIFIED
        reason = "insufficient lexical overlap with the cited source"

    return ClaimVerification(
        index=index,
        claim_text=claim_text,
        source_ids=source_ids,
        quote=quote,
        status=status,
        quote_verified=quote_verified,
        quote_score=quote_score,
        quote_method=quote_method,
        coverage=round(coverage, 4),
        contradiction=contradiction,
        reason=reason,
    )


def verify_claim(
    claim_text: str,
    source_texts: dict[str, str],
    *,
    source_ids: list[str] | None = None,
    quote: str | None = None,
    index: int = 0,
) -> ClaimVerification:
    """Verify a single claim against a mapping of source id -> source text."""
    return _verify_claim(index, claim_text, list(source_ids or []), quote, source_texts)


def verify_answer(
    answer: AnswerResponse,
    source_texts: dict[str, str],
    *,
    policy: str = "mark",
) -> VerificationReport:
    """Verify every claim in an :class:`AnswerResponse` against source texts.

    *source_texts* maps temporary source ids (``S1``...) to the source text.
    Claims citing unknown ids are rejected (unsupported).  ``policy`` is
    ``"remove"`` (drop unsupported claims) or ``"mark"`` (keep, clearly flagged).
    """
    results = [
        _verify_claim(i, claim.text, claim.source_ids, claim.quote, source_texts)
        for i, claim in enumerate(answer.claims)
    ]
    for result in results:
        if result.status is VerificationStatus.UNSUPPORTED:
            result.action = "removed" if policy == "remove" else "marked"
        else:
            result.action = "kept"
    return VerificationReport(
        results=results,
        answer_markdown=answer.answer_markdown,
        confidence=answer.confidence,
        missing_info=answer.missing_info,
        policy=policy,
    )
