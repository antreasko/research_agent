"""Failure-case tests for number-exact quote and claim verification."""

from __future__ import annotations

import pytest

from research_agent.models import CitedFinding, EvidenceItem, SourceSupport
from research_agent.validation.quotes import (
    extract_numbers,
    match_quote_in_source,
    verify_finding_quotes,
)

SOHO_SOURCE = (
    "In the SOHO-01 trial the objective response rate was 57% among 69 treatment-naive "
    "patients with median PFS of 5.8 months."
)
SOHO_QUOTE = "the objective response rate was 57% among 69 treatment-naive patients"


def _registry() -> dict[str, EvidenceItem]:
    return {
        "S1": EvidenceItem(
            source_id="S1",
            canonical_url="https://pubmed.ncbi.nlm.nih.gov/1000001",
            original_url="https://pubmed.ncbi.nlm.nih.gov/1000001/",
            domain="pubmed.ncbi.nlm.nih.gov",
            title="Sevabertinib in HER2-mutant NSCLC: SOHO-01",
            snippets=[SOHO_SOURCE],
            published_date="2026-09-09",
        ),
        "S2": EvidenceItem(
            source_id="S2",
            canonical_url="https://fda.gov/drugs/approval",
            original_url="https://fda.gov/drugs/approval",
            domain="fda.gov",
            title="FDA approval notice",
            snippets=["Zongertinib showed an ORR of 76% (95% CI 65-85) by BICR."],
        ),
    }


def _finding(claim: str, quote: str, source_id: str = "S1") -> CitedFinding:
    return CitedFinding(
        claim=claim,
        source_ids=[source_id],
        supporting_quotes=[SourceSupport(source_id=source_id, supporting_quote=quote)],
    )


def test_exact_quote_is_supported() -> None:
    assert match_quote_in_source(SOHO_QUOTE, SOHO_SOURCE) == ("supported", 1.0)


@pytest.mark.parametrize(
    "altered_quote",
    [
        "the objective response rate was 75% among 69 treatment-naive patients",
        "the objective response rate was 57% among 96 treatment-naive patients",
        "objective response rate was 57% among 69 treatment-naive patients with median PFS of 8.5 months",
    ],
)
def test_changed_or_swapped_number_is_unsupported(altered_quote: str) -> None:
    status, score = match_quote_in_source(altered_quote, SOHO_SOURCE)
    assert status == "unsupported"
    # The wording alone would have passed: only the number check rejects it.
    assert score >= 0.80


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        ("median PFS of 5·8 months", "median PFS of 5.8 months in the cohort"),
        ("ORR was 57 % among 69 patients", "ORR was 57% among 69 patients"),
        ("enrolled 1,234 patients across 22 trials", "enrolled 1234 patients across 22 trials"),
        ("ORR 76% (95% CI 65–85) by BICR", "ORR 76% (95% CI 65-85) by BICR"),
    ],
)
def test_number_formatting_differences_are_tolerated(quote: str, source: str) -> None:
    status, _ = match_quote_in_source(quote, source)
    assert status == "supported"


def test_digits_inside_names_ids_and_phase_labels_are_not_numbers() -> None:
    text = "HER2 PD-L1 KRYSTAL-12 NCT06396065 [S1] Phase 3 Phase 2/3 trial, HR 0.52, n=376"
    assert extract_numbers(text) == ["0.52", "376"]


def test_quote_with_changed_number_names_the_number_in_the_note() -> None:
    finding = _finding(
        "Sevabertinib showed an ORR of 75%.",
        "the objective response rate was 75% among 69 treatment-naive patients",
    )
    status, note, verified = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "unsupported"
    assert note is not None and "75" in note
    assert verified[0].missing_numbers == ["75"]


def test_real_quote_with_different_claim_number_is_unsupported() -> None:
    finding = _finding("Sevabertinib showed an ORR of 75% in 69 patients.", SOHO_QUOTE)
    status, note, _ = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "unsupported"
    assert note is not None and "Claim number(s) 75" in note


def test_claim_number_found_in_source_text_but_not_quote_is_supported() -> None:
    finding = _finding("Sevabertinib: ORR 57% in 69 patients, median PFS 5.8 months.", SOHO_QUOTE)
    status, note, _ = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "supported"
    assert note is None


def test_claim_year_backed_by_source_publication_date_is_supported() -> None:
    finding = _finding("In 2026, SOHO-01 reported an ORR of 57% in 69 patients.", SOHO_QUOTE)
    status, _, _ = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "supported"


def test_quote_attributed_to_wrong_source_is_unsupported() -> None:
    finding = _finding("Zongertinib ORR was 76%.", "Zongertinib showed an ORR of 76%", "S1")
    status, _, verified = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "unsupported"
    assert verified[0].status == "unsupported"


def test_made_up_quote_is_unsupported() -> None:
    finding = _finding(
        "Sevabertinib cured most patients.",
        "sevabertinib achieved complete cure in the majority of treated patients",
    )
    status, _, _ = verify_finding_quotes(finding, _registry(), {"S1": 1})
    assert status == "unsupported"
