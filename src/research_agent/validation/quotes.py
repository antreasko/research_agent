"""Deterministic quote-in-source verification with normalization and fuzzy tolerance.

Words are matched with fuzzy tolerance, but numbers must match exactly: a quote or claim whose
numbers do not appear in its cited source is unsupported, however similar the wording.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from research_agent.models import (
    CitedFinding,
    EvidenceItem,
    GroundingStatus,
    VerifiedQuote,
)

SUPPORTED_THRESHOLD = 0.80
PARTIAL_THRESHOLD = 0.60
MIN_QUOTE_CHARS = 10
MIN_QUOTE_TOKENS = 3
WINDOW_PREFILTER_OVERLAP = 0.45

ELLIPSIS_SPLIT_RE = re.compile(r"(?:\.\.\.|…)+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9%.]+")
DOT_BOUNDARY_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
WHITESPACE_RE = re.compile(r"\s+")

CHAR_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        # The Lancet writes decimals with a middle dot (5\u00b78 months).
        "\u00b7": ".",
    }
)

THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Trial phases are written both as "Phase 3" and "Phase III", so they are not compared as numbers.
PHASE_LABEL_RE = re.compile(r"\bphase\s*\d+[a-z]?(?:\s*/\s*\d+[a-z]?)?\b", re.IGNORECASE)
# A standalone number: not part of a name or ID such as HER2, PD-L1, KRYSTAL-12, NCT06396065, S1.
STANDALONE_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])(?<![A-Za-z]-)\d+(?:\.\d+)?(?![A-Za-z0-9])")


def normalize_for_matching(text: str) -> str:
    """Normalize unicode, punctuation, case, and whitespace for tolerant quote matching."""
    cleaned = unicodedata.normalize("NFKC", text).translate(CHAR_REPLACEMENTS).lower()
    cleaned = DOT_BOUNDARY_RE.sub(" ", cleaned)
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def _canonical_number(raw: str) -> str:
    """Drop leading and trailing zeros so 05, 5.0 and 5 compare equal, but 5.8 and 8.5 do not."""
    whole, _, fraction = raw.partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return f"{whole}.{fraction}" if fraction else whole


def extract_numbers(text: str) -> list[str]:
    """Return the standalone numbers in `text`, in order of appearance, in canonical form.

    Formatting differences are ignored (5·8 = 5.8, 1,234 = 1234, 57 % = 57%); percent signs are
    not compared. Digits inside names and identifiers (HER2, KRYSTAL-12, NCT IDs, S1) and trial
    phase labels ("Phase 3") are skipped.
    """
    cleaned = unicodedata.normalize("NFKC", text).translate(CHAR_REPLACEMENTS)
    cleaned = THOUSANDS_SEPARATOR_RE.sub("", cleaned)
    cleaned = PHASE_LABEL_RE.sub(" ", cleaned)
    return [_canonical_number(match) for match in STANDALONE_NUMBER_RE.findall(cleaned)]


def missing_numbers(text: str, reference_text: str) -> list[str]:
    """Return numbers in `text` that do not appear anywhere in `reference_text`."""
    available = set(extract_numbers(reference_text))
    missing: list[str] = []
    for number in extract_numbers(text):
        if number not in available and number not in missing:
            missing.append(number)
    return missing


def _best_window_similarity(quote_tokens: list[str], source_tokens: list[str]) -> float:
    """Return the highest combined token-overlap and sequence similarity across source windows."""
    q_len = len(quote_tokens)
    s_len = len(source_tokens)
    if q_len == 0 or s_len == 0:
        return 0.0

    quote_str = " ".join(quote_tokens)
    quote_set = set(quote_tokens)
    window_size = min(s_len, max(q_len, q_len + 2))
    best = 0.0

    for start in range(0, max(1, s_len - window_size + 1)):
        window = source_tokens[start : start + window_size]
        overlap = len(quote_set.intersection(window)) / len(quote_set)
        if overlap < WINDOW_PREFILTER_OVERLAP:
            continue
        seq_ratio = SequenceMatcher(None, quote_str, " ".join(window)).ratio()
        combined = 0.5 * overlap + 0.5 * seq_ratio
        if combined > best:
            best = combined
            if best >= 0.95:
                break
    return round(best, 4)


def match_quote_in_source(quote: str, source_text: str) -> tuple[GroundingStatus, float]:
    """Verify whether `quote` appears in `source_text`.

    Wording is matched with fuzzy tolerance; every number in the quote must also appear in the
    source, otherwise the quote is unsupported regardless of its similarity score.
    """
    status, score = _match_wording(quote, source_text)
    if status != "unsupported" and missing_numbers(quote, source_text):
        return "unsupported", score
    return status, score


def _match_wording(quote: str, source_text: str) -> tuple[GroundingStatus, float]:
    """Match `quote` against `source_text` after normalization with fuzzy tolerance."""
    norm_source = normalize_for_matching(source_text)
    norm_quote = normalize_for_matching(quote)
    if not norm_source or len(norm_quote) < MIN_QUOTE_CHARS:
        return "unsupported", 0.0

    quote_tokens = norm_quote.split()
    if len(quote_tokens) < MIN_QUOTE_TOKENS:
        return "unsupported", 0.0

    if norm_quote in norm_source:
        return "supported", 1.0

    # Support quotes shortened with ellipses ("clause A ... clause B") if every segment matches.
    raw_segments = [normalize_for_matching(seg) for seg in ELLIPSIS_SPLIT_RE.split(quote)]
    segments = [seg for seg in raw_segments if len(seg.split()) >= MIN_QUOTE_TOKENS]
    if len(segments) >= 2 and all(seg in norm_source for seg in segments):
        return "supported", 0.95

    score = _best_window_similarity(quote_tokens, norm_source.split())
    if score >= SUPPORTED_THRESHOLD:
        return "supported", score
    if score >= PARTIAL_THRESHOLD:
        return "partially_supported", score
    return "unsupported", score


def _verify_single_quote(
    source_id: str,
    quote: str,
    registry: dict[str, EvidenceItem],
    assigned_numbers: dict[str, int],
) -> VerifiedQuote:
    sid = source_id.strip().strip("[]").upper()
    item = registry.get(sid)
    if item is None:
        return VerifiedQuote(source_id=sid, quote=quote.strip(), status="unsupported")
    source_text = item.combined_text()
    status, score = match_quote_in_source(quote, source_text)
    return VerifiedQuote(
        source_id=sid,
        citation_number=assigned_numbers.get(sid),
        quote=quote.strip(),
        status=status,
        match_score=score,
        missing_numbers=missing_numbers(quote, source_text),
    )


def _cited_reference_text(
    finding: CitedFinding, verified: list[VerifiedQuote], registry: dict[str, EvidenceItem]
) -> str:
    """Join the finding's quotes with the title, date and text of every source it cites."""
    cited_ids = {sid.strip().strip("[]").upper() for sid in finding.source_ids}
    cited_ids.update(q.source_id for q in verified)
    parts = [q.quote for q in verified]
    for sid in sorted(cited_ids):
        item = registry.get(sid)
        if item is not None:
            parts.extend([item.title, item.published_date or "", item.combined_text()])
    return "\n".join(parts)


def verify_finding_quotes(
    finding: CitedFinding,
    registry: dict[str, EvidenceItem],
    assigned_numbers: dict[str, int],
) -> tuple[GroundingStatus, str | None, list[VerifiedQuote]]:
    """Check every supporting quote attached to a finding against its cited source text."""
    if not finding.supporting_quotes:
        return (
            "unsupported",
            "No supporting quote provided to verify this finding against its cited source.",
            [],
        )

    verified = [
        _verify_single_quote(s.source_id, s.supporting_quote, registry, assigned_numbers)
        for s in finding.supporting_quotes
    ]
    if any(q.status == "supported" for q in verified):
        status: GroundingStatus = "supported"
        note: str | None = None
    elif any(q.status == "partially_supported" for q in verified):
        status = "partially_supported"
        note = "Supporting quote partially matched the cited source after normalization."
    else:
        quote_numbers = [n for q in verified for n in q.missing_numbers]
        if quote_numbers:
            note = (
                f"Supporting quote number(s) {', '.join(dict.fromkeys(quote_numbers))} "
                "not found in the cited source."
            )
        else:
            note = "Supporting quote(s) did not match the cited source snippet or extracted text."
        return "unsupported", note, verified

    # A real quote does not prove the claim: every number in the claim must be in the evidence.
    unbacked = missing_numbers(finding.claim, _cited_reference_text(finding, verified, registry))
    if unbacked:
        return (
            "unsupported",
            f"Claim number(s) {', '.join(unbacked)} not found in the quotes or cited sources.",
            verified,
        )
    return status, note, verified
