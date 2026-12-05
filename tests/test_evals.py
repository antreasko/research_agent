"""Offline unit tests for evaluation dataset loading, deterministic metrics, JSON saving, and Langfuse scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.metrics import (
    CaseComparison,
    EvalCase,
    MetricResult,
    SystemEvalResult,
    compute_deterministic_metrics,
    extract_retrieval_context,
    extract_trial_ids,
    format_actual_output,
    format_expected_output,
    has_internal_source_ids,
    has_raw_urls,
    load_dataset,
)
from evals.reporting import save_results_json, summarize_comparisons
from evals.run_eval import push_langfuse_scores
from evals.variability import summarize_variability

from research_agent.config import Settings
from research_agent.models import (
    CitationRecord,
    CitationValidationReport,
    EvidenceItem,
    ExecutionMetrics,
    FinalResearchResponse,
    ValidatedFinding,
)
from research_agent.observability.langfuse import ObservabilityManager


class _ScoreRecordingClient:
    def __init__(self) -> None:
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0

    def create_score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def flush(self) -> None:
        self.flushed += 1


def test_dataset_yaml_loads_expected_cases() -> None:
    cases = load_dataset(Path("evals/dataset.yaml"))
    assert len(cases) >= 10
    ids = {c.id for c in cases}
    assert "q01_flaura" in ids
    assert "q02_codebreak200" in ids
    assert any(c.expect_abstain for c in cases)


def test_has_raw_urls_allows_markdown_links_but_catches_bare_urls() -> None:
    clean = "Osimertinib improved PFS [[1]](https://pubmed.ncbi.nlm.nih.gov/31751012) and OS."
    dirty = "See https://pubmed.ncbi.nlm.nih.gov/31751012 for trial outcomes."
    assert has_raw_urls(clean) is False
    assert has_raw_urls(dirty) is True


def test_compute_deterministic_metrics_validates_all_guards() -> None:
    case = EvalCase(
        id="q01_flaura",
        type="factual",
        question="What did FLAURA show?",
        expect_abstain=False,
        expected_key_facts=["Improved PFS and OS"],
        must_not=["Claims Phase II"],
    )
    response = FinalResearchResponse(
        executive_summary_markdown="FLAURA showed longer PFS [[1]](https://pubmed.ncbi.nlm.nih.gov/1).",
        findings=[
            ValidatedFinding(
                claim="Osimertinib improved OS.",
                evidence_strength="established",
                citation_numbers=[1],
                citation_links_markdown="[[1]](https://pubmed.ncbi.nlm.nih.gov/1)",
                has_valid_citation=True,
            )
        ],
        citations=[
            CitationRecord(
                number=1,
                source_id="S1",
                title="FLAURA",
                url="https://pubmed.ncbi.nlm.nih.gov/1",
                domain="pubmed.ncbi.nlm.nih.gov",
                is_trusted_domain=True,
            )
        ],
        validation_report=CitationValidationReport(
            total_references_checked=2,
            valid_references=2,
            invalid_source_ids=[],
            uncited_findings_count=0,
            citation_validity_rate=1.0,
            citation_coverage_rate=1.0,
            authoritative_source_ratio=1.0,
        ),
    )
    evidence = [
        EvidenceItem(
            source_id="S1",
            canonical_url="https://pubmed.ncbi.nlm.nih.gov/1",
            original_url="https://pubmed.ncbi.nlm.nih.gov/1",
            domain="pubmed.ncbi.nlm.nih.gov",
            title="FLAURA",
            snippets=["PFS 18.9 vs 10.2 months."],
            extracted_excerpts=["OS 38.6 vs 31.8 months."],
        )
    ]
    output: dict[str, Any] = {
        "plan_summary": "plan",
        "research_plan": None,
        "response": response,
        "evidence": evidence,
        "executed_queries": [],
        "metrics": ExecutionMetrics(),
        "warnings": [],
    }

    det = compute_deterministic_metrics(output, case)  # type: ignore[arg-type]
    assert det.citation_validity_ok is True
    assert det.no_uncited_findings_ok is True
    assert det.claim_support_rate == 1.0
    assert det.all_claims_supported_ok is True
    assert det.duplicate_citation_works_count == 0
    assert det.no_duplicate_citations_ok is True
    assert det.no_internal_source_ids_ok is True
    assert det.no_raw_urls_in_summary_ok is True
    assert det.abstention_match_ok is True
    assert det.authoritative_source_ratio == 1.0

    actual_text = format_actual_output(response)
    assert "Osimertinib improved OS." in actual_text
    assert "Must NOT contain:" in format_expected_output(case)
    ctx = extract_retrieval_context(evidence)
    assert len(ctx) == 1
    assert "OS 38.6 vs 31.8 months." in ctx[0]


def test_langfuse_score_push_and_json_report_persistence(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    fake_client = _ScoreRecordingClient()
    obs = ObservabilityManager(test_settings, client=fake_client)

    case = EvalCase(id="q01", type="factual", question="Q?", expected_key_facts=["Fact 1"])
    ad = SystemEvalResult(
        system="adaptive",
        actual_output="Answer",
        latency_ms=1200.0,
        tavily_credits=2,
        total_tokens=1500,
        trace_id="trace-1",
        deterministic=compute_deterministic_metrics(
            {  # type: ignore[arg-type]
                "plan_summary": "",
                "research_plan": None,
                "response": FinalResearchResponse(
                    executive_summary_markdown="Grounded [[1]](https://pubmed.ncbi.nlm.nih.gov/1).",
                    validation_report=CitationValidationReport(
                        citation_validity_rate=1.0,
                        citation_coverage_rate=1.0,
                        authoritative_source_ratio=1.0,
                    ),
                ),
                "evidence": [],
                "executed_queries": [],
                "metrics": ExecutionMetrics(),
                "warnings": [],
            },
            case,
        ),
        deepeval={
            "faithfulness": MetricResult(
                name="faithfulness", score=0.95, threshold=0.8, passed=True, reason="Supported."
            )
        },
    )
    bl = SystemEvalResult(
        system="baseline",
        actual_output="See https://example.com",
        latency_ms=800.0,
        tavily_credits=1,
        total_tokens=900,
        trace_id="trace-2",
        has_raw_urls_in_output=True,
        deepeval={
            "faithfulness": MetricResult(
                name="faithfulness", score=0.70, threshold=0.8, passed=False
            )
        },
    )

    push_langfuse_scores(obs, ad)
    obs.flush()
    score_names = {s["name"] for s in fake_client.scores}
    assert "det.citation_validity_ok" in score_names
    assert "det.claim_support_rate" in score_names
    assert "det.all_claims_supported_ok" in score_names
    assert "det.no_duplicate_citations_ok" in score_names
    assert "det.no_internal_source_ids_ok" in score_names
    assert "deepeval.faithfulness" in score_names
    assert fake_client.flushed == 1

    comparisons = [CaseComparison(case=case, expected_output="Fact 1", adaptive=ad, baseline=bl)]
    summary = summarize_comparisons(comparisons)
    assert summary["adaptive"]["avg_faithfulness"] == 0.95
    assert summary["adaptive"]["avg_claim_support_rate"] == 1.0
    assert summary["baseline"]["avg_faithfulness"] == 0.7

    saved = save_results_json(comparisons, summary, output_dir=tmp_path, settings=test_settings)
    assert saved.exists()
    assert (tmp_path / "latest.json").exists()
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["summary"]["adaptive"]["avg_faithfulness"] == 0.95
    assert len(loaded["cases"]) == 1


def test_deterministic_eval_flags_duplicate_cited_works() -> None:
    case = EvalCase(id="q_dup", type="factual", question="KRYSTAL-12?")
    response = FinalResearchResponse(
        executive_summary_markdown="Adagrasib improved PFS [[1]](https://pubmed.ncbi.nlm.nih.gov/41546388/) [[2]](https://pmc.ncbi.nlm.nih.gov/articles/PMC12958112/).",
        citations=[
            CitationRecord(
                number=1,
                source_id="S1",
                work_key="pmid:41546388",
                title="Adagrasib versus docetaxel in previously treated KRAS G12C-mutated NSCLC: KRYSTAL-12 - PubMed",
                url="https://pubmed.ncbi.nlm.nih.gov/41546388/",
                domain="pubmed.ncbi.nlm.nih.gov",
                is_trusted_domain=True,
            ),
            CitationRecord(
                number=2,
                source_id="S2",
                work_key="pmcid:PMC12958112",
                title="Adagrasib versus docetaxel in previously treated KRAS G12C-mutated NSCLC: KRYSTAL-12 - PMC",
                url="https://pmc.ncbi.nlm.nih.gov/articles/PMC12958112/",
                domain="pmc.ncbi.nlm.nih.gov",
                is_trusted_domain=True,
            ),
        ],
    )
    det = compute_deterministic_metrics(
        {  # type: ignore[arg-type]
            "plan_summary": "",
            "research_plan": None,
            "response": response,
            "evidence": [],
            "executed_queries": [],
            "metrics": ExecutionMetrics(),
            "warnings": [],
        },
        case,
    )
    assert det.duplicate_citation_works_count == 1
    assert det.no_duplicate_citations_ok is False


def test_has_internal_source_ids_catches_leaks_and_ignores_trial_codes() -> None:
    assert (
        has_internal_source_ids("Trial S1800E showed activity [[1]](https://example.org/S1).")
        is False
    )
    assert has_internal_source_ids("Improved PFS [S1] in Phase III.") is True
    assert has_internal_source_ids("Reported across sites (S2, S5).") is True
    assert has_internal_source_ids("See studies S4-S7 for details.") is True


def _repeat_result(
    works: list[str], trials: list[str], findings: int, score: float
) -> SystemEvalResult:
    return SystemEvalResult(
        system="adaptive",
        actual_output="",
        cited_works=works,
        trial_ids=trials,
        findings_count=findings,
        deepeval={"factual_accuracy": MetricResult(name="factual_accuracy", score=score)},
    )


def test_variability_reports_source_and_trial_stability_across_repeats() -> None:
    case = EvalCase(id="q_nsclc", type="time_sensitive", question="Latest NSCLC trials?")
    runs = [
        _repeat_result(["pmid:1", "pmid:2"], ["NCT00000001"], 4, 0.9),
        _repeat_result(["pmid:1", "pmid:3"], ["NCT00000001", "NCT00000002"], 6, 0.7),
        _repeat_result(["pmid:1", "pmid:2"], [], 5, 0.8),
    ]
    comparisons = [
        CaseComparison(case=case, repeat=i, expected_output="", adaptive=r)
        for i, r in enumerate(runs, start=1)
    ]
    single = EvalCase(id="q_once", type="factual", question="Once?")
    comparisons.append(CaseComparison(case=single, expected_output="", adaptive=runs[0]))

    rows = summarize_variability(comparisons)

    assert [r.case_id for r in rows] == ["q_nsclc"]  # single-run cases have no variability
    row = rows[0]
    assert row.runs == 3
    # Pairwise source Jaccard: (1/3 + 1 + 1/3) / 3
    assert row.mean_work_jaccard == round((1 / 3 + 1 + 1 / 3) / 3, 4)
    assert row.core_work_fraction == round(1 / 3, 4)
    assert row.unique_works == 3
    assert row.mean_trial_jaccard == round((0.5 + 0.0 + 0.0) / 3, 4)
    assert row.unique_trials == 2
    assert (row.findings_min, row.findings_max) == (4, 6)
    assert row.deepeval_mean_std == 0.0816


def test_extract_trial_ids_normalizes_and_deduplicates() -> None:
    text = "HARMONi (NCT06396065) and nct06396065; HERON-Lung01 NCT06671379."
    assert extract_trial_ids(text) == ["NCT06396065", "NCT06671379"]
