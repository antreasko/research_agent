"""Unit tests for deterministic citation validation, quote-in-source grounding, and hallucination stripping."""

from __future__ import annotations

from research_agent.models import CitedFinding, EvidenceItem, SourceSupport, StructuredAnswer
from research_agent.validation.citations import validate_and_render_citations
from research_agent.validation.quotes import match_quote_in_source, normalize_for_matching


def _sample_evidence() -> list[EvidenceItem]:
    return [
        EvidenceItem(
            source_id="S1",
            canonical_url="https://pubmed.ncbi.nlm.nih.gov/36754055",
            original_url="https://pubmed.ncbi.nlm.nih.gov/36754055/",
            domain="pubmed.ncbi.nlm.nih.gov",
            title="CodeBreaK 200 Phase III Trial",
            snippets=[
                "Sotorasib showed superior progression-free survival (5.6 vs 4.5 months) compared with docetaxel in KRAS G12C NSCLC."
            ],
            extracted_excerpts=[
                "Overall survival did not differ significantly between treatment groups (HR 1.01)."
            ],
            published_date="2023-02-07",
            authority_weight=1.0,
            is_trusted_domain=True,
            composite_score=0.91,
        ),
        EvidenceItem(
            source_id="S2",
            canonical_url="https://www.fda.gov/drugs/kras-inhibitors",
            original_url="https://www.fda.gov/drugs/kras-inhibitors",
            domain="fda.gov",
            title="FDA Oncology Approvals",
            snippets=[
                "Adagrasib received accelerated approval for previously treated KRAS G12C-mutated locally advanced or metastatic NSCLC."
            ],
            published_date="2025-05-01",
            authority_weight=1.0,
            is_trusted_domain=True,
            composite_score=0.88,
        ),
    ]


def test_quote_matcher_handles_normalization_ellipsis_and_fuzzy_tolerance() -> None:
    source = (
        "In the FLAURA Phase III trial, osimertinib significantly prolonged progression-free "
        "survival (18.9 vs 10.2 months; HR 0.46) and median overall survival was 38.6 months."
    )
    assert normalize_for_matching("“18.9” vs. 10.2—months!") == "18.9 vs 10.2 months"

    # Exact after punctuation/case normalization
    status, score = match_quote_in_source(
        "Osimertinib significantly prolonged progression-free survival (18.9 vs 10.2 months)",
        source,
    )
    assert status == "supported"
    assert score == 1.0

    # Ellipsis-shortened quote spanning two verbatim clauses
    status, score = match_quote_in_source(
        "osimertinib significantly prolonged ... median overall survival was 38.6 months",
        source,
    )
    assert status == "supported"
    assert score >= 0.95

    # Minor wording slip tolerated via sliding-window similarity
    status, score = match_quote_in_source(
        "osimertinib significantly prolonged progression free survival 18.9 vs 10.2 mos",
        source,
    )
    assert status in ("supported", "partially_supported")
    assert score >= 0.60

    # Fabricated quote rejected as unsupported
    status, score = match_quote_in_source(
        "osimertinib achieved 95 percent complete cure rate in Phase II patients",
        source,
    )
    assert status == "unsupported"
    assert score < 0.60


def test_validator_verifies_quotes_keeps_unsupported_findings_and_reports_support_rate() -> None:
    draft = StructuredAnswer(
        executive_summary=(
            "Sotorasib improved PFS in Phase III [S1], while adagrasib was approved [S2, S99]. "
            "See also https://hallucinated.example.com/fake-trial for details."
        ),
        findings=[
            CitedFinding(
                claim="Sotorasib improved PFS vs docetaxel in CodeBreaK 200.",
                evidence_strength="established",
                source_ids=["S1"],
                supporting_quotes=[
                    SourceSupport(
                        source_id="S1",
                        supporting_quote="Sotorasib showed superior progression-free survival (5.6 vs 4.5 months) compared with docetaxel",
                    )
                ],
            ),
            CitedFinding(
                claim="Adagrasib showed 99% cure rate in first-line therapy.",
                evidence_strength="preliminary",
                source_ids=["S2"],
                supporting_quotes=[
                    SourceSupport(
                        source_id="S2",
                        supporting_quote="Adagrasib cured 99% of first-line lung cancer patients in Phase III",
                    )
                ],
            ),
            CitedFinding(
                claim="Fabricated drug achieved 100% OS.",
                evidence_strength="preliminary",
                source_ids=["S42"],
                supporting_quotes=[],
            ),
        ],
        conflicts_and_limitations=["OS benefit was not statistically significant [S1]."],
        insufficient_evidence=False,
    )

    result = validate_and_render_citations(draft, _sample_evidence())

    # Verified citations mapped sequentially to original URLs of kept sources
    assert len(result.citations) == 2
    assert result.citations[0].url == "https://pubmed.ncbi.nlm.nih.gov/36754055/"
    assert result.citations[1].url == "https://www.fda.gov/drugs/kras-inhibitors"

    # Inline markdown links rendered; fake URL & fake IDs stripped
    assert "[[1]](https://pubmed.ncbi.nlm.nih.gov/36754055/)" in result.executive_summary_markdown
    assert "[[2]](https://www.fda.gov/drugs/kras-inhibitors)" in result.executive_summary_markdown
    assert "S99" not in result.executive_summary_markdown
    assert "hallucinated.example.com" not in result.executive_summary_markdown

    # Unsupported findings are preserved in output (never dropped) and clearly flagged
    assert len(result.findings) == 3
    assert result.findings[0].grounding_status == "supported"
    assert result.findings[0].verified_quotes[0].match_score == 1.0
    assert result.findings[1].grounding_status == "unsupported"
    assert result.findings[1].grounding_note is not None
    assert result.findings[2].grounding_status == "unsupported"
    assert result.findings[2].has_valid_citation is False

    # Validation report tracks claim_support_rate alongside citation validity/coverage
    report = result.validation_report
    assert set(report.invalid_source_ids) == {"S99", "S42"}
    assert report.uncited_findings_count == 1
    assert report.supported_findings_count == 1
    assert report.unsupported_findings_count == 2
    assert report.claim_support_rate == round(1 / 3, 4)
    assert report.authoritative_source_ratio == 1.0


def test_validator_handles_insufficient_evidence_abstention_cleanly() -> None:
    draft = StructuredAnswer(
        executive_summary="No clinical trial evidence supports this fictional compound.",
        findings=[],
        insufficient_evidence=True,
        abstention_reason="Retrieved literature contains no Phase III studies for Compound-XYZ.",
    )
    result = validate_and_render_citations(draft, _sample_evidence())
    assert result.insufficient_evidence is True
    assert result.validation_report.citation_coverage_rate == 1.0
    assert result.validation_report.citation_validity_rate == 1.0
    assert result.validation_report.claim_support_rate == 1.0


def _news_source(source_id: str = "S3") -> EvidenceItem:
    return EvidenceItem(
        source_id=source_id,
        canonical_url="https://biopharma-asia.com/iza-bren-phase-iii",
        original_url="https://biopharma-asia.com/iza-bren-phase-iii",
        domain="biopharma-asia.com",
        title="Iza-bren nearly doubles PFS in Phase III",
        snippets=["Iza-bren improved median progression-free survival to 11.1 versus 5.7 months."],
        is_trusted_domain=False,
    )


def _social_source(source_id: str = "S4") -> EvidenceItem:
    return EvidenceItem(
        source_id=source_id,
        canonical_url="https://facebook.com/oncodaily/posts/1",
        original_url="https://www.facebook.com/oncodaily/posts/1",
        domain="facebook.com",
        title="OncoDaily on Facebook",
        snippets=["The FDA has declined approval of ivonescimab plus chemotherapy."],
    )


def test_validator_converts_bare_ids_and_ranges_and_keeps_trial_codes() -> None:
    draft = StructuredAnswer(
        executive_summary="Adagrasib was approved [S2]; sotorasib data come from [S1] and [S3].",
        findings=[],
        conflicts_and_limitations=[
            "Some summaries come from news sites (S1, S3) rather than primary publications.",
            "Sources S1-S3 are not systematic; S2–3 overlap.",
            "Lung-MAP S1800E and SWOG S1400 are design reports; S99 and S20-S90 are unknown.",
        ],
    )

    result = validate_and_render_citations(draft, [*_sample_evidence(), _news_source()])

    # S2 was cited first, so it is [1]; bare and ranged IDs must map to their own numbers.
    assert {c.source_id: c.number for c in result.citations} == {"S2": 1, "S1": 2, "S3": 3}
    links = {
        1: "[[1]](https://www.fda.gov/drugs/kras-inhibitors)",
        2: "[[2]](https://pubmed.ncbi.nlm.nih.gov/36754055/)",
        3: "[[3]](https://biopharma-asia.com/iza-bren-phase-iii)",
    }
    bare, ranged, untouched = result.conflicts_and_limitations
    assert (
        bare
        == f"Some summaries come from news sites ({links[2]}, {links[3]}) rather than primary publications."
    )
    assert (
        ranged
        == f"Sources {links[2]}, {links[1]}, {links[3]} are not systematic; {links[1]}, {links[3]} overlap."
    )
    assert untouched == (
        "Lung-MAP S1800E and SWOG S1400 are design reports; S99 and S20-S90 are unknown."
    )


def test_limitations_never_add_references_for_dismissed_sources() -> None:
    draft = StructuredAnswer(
        executive_summary="Sotorasib improved PFS [S1].",
        findings=[],
        conflicts_and_limitations=["[S4] adds nothing beyond [S1]; S1-S4 are not systematic."],
    )

    result = validate_and_render_citations(
        draft, [*_sample_evidence(), _news_source(), _social_source()]
    )

    assert [c.source_id for c in result.citations] == ["S1"]
    assert result.validation_report.authoritative_source_ratio == 1.0
    link = "[[1]](https://pubmed.ncbi.nlm.nih.gov/36754055/)"
    assert result.conflicts_and_limitations == [
        f"facebook.com adds nothing beyond {link}; "
        f"{link}, fda.gov, biopharma-asia.com, facebook.com are not systematic."
    ]


def _quoted_finding(source_id: str) -> CitedFinding:
    return CitedFinding(
        claim="Iza-bren improved progression-free survival.",
        evidence_strength="emerging",
        source_ids=[source_id],
        supporting_quotes=[
            SourceSupport(
                source_id=source_id,
                supporting_quote="Iza-bren improved median progression-free survival to 11.1 versus 5.7 months",
            )
        ],
    )


def test_findings_relying_only_on_flagged_sources_show_caution() -> None:
    blocked = _news_source("S4").model_copy(
        update={
            "canonical_url": "https://www.sciencedirect.com/science/article/pii/X1",
            "original_url": "https://www.sciencedirect.com/science/article/pii/X1",
            "snippets": [
                "Please complete the CAPTCHA to continue. Iza-bren improved median "
                "progression-free survival to 11.1 versus 5.7 months."
            ],
        }
    )
    draft = StructuredAnswer(
        executive_summary="Summary.",
        findings=[_quoted_finding("S3"), _quoted_finding("S4")],
        unreliable_source_ids=["S3"],
    )

    result = validate_and_render_citations(draft, [*_sample_evidence(), _news_source(), blocked])

    model_flagged, captcha_page = result.findings
    assert model_flagged.grounding_status == "caution"
    assert captcha_page.grounding_status == "caution"
    assert captcha_page.grounding_note is not None
    report = result.validation_report
    assert report.flagged_source_ids == ["S3", "S4"]
    assert report.caution_findings_count == 2
    assert report.supported_findings_count == 0
    assert report.claim_support_rate == 0.0

    # A finding that also cites an unflagged source stays verified.
    corroborated = _quoted_finding("S3").model_copy(update={"source_ids": ["S3", "S1"]})
    mixed = validate_and_render_citations(
        draft.model_copy(update={"findings": [corroborated]}),
        [*_sample_evidence(), _news_source()],
    )
    assert mixed.findings[0].grounding_status == "supported"


def test_validator_downgrades_established_findings_without_trusted_citations() -> None:
    finding = CitedFinding(
        claim="Iza-bren improved PFS in Phase III PANKU-Lung01.",
        evidence_strength="established",
        source_ids=["S3"],
    )
    trusted_finding = CitedFinding(
        claim="Sotorasib improved PFS vs docetaxel.",
        evidence_strength="established",
        source_ids=["S1", "S3"],
    )
    draft = StructuredAnswer(executive_summary="Summary.", findings=[finding, trusted_finding])
    evidence = [*_sample_evidence(), _news_source()]

    result = validate_and_render_citations(draft, evidence)

    assert result.findings[0].evidence_strength == "emerging"
    assert result.findings[0].strength_note is not None
    assert result.findings[1].evidence_strength == "established"
    assert result.findings[1].strength_note is None

    unenforced = validate_and_render_citations(
        draft, evidence, require_trusted_for_established=False
    )
    assert unenforced.findings[0].evidence_strength == "established"
