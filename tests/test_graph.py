"""End-to-end mocked LangGraph StateGraph routing, refinement, budget cap, and streaming tests."""

from __future__ import annotations

import time

import pytest
from tests.conftest import MockLLMProvider, MockSearchProvider

from research_agent.config import DomainProfile, ExecutionBudget, Settings
from research_agent.graph.nodes import _budget_stop_reason
from research_agent.models import (
    CitedFinding,
    EvidenceAssessment,
    ExecutionMetrics,
    PlannedQuery,
    RawSearchHit,
    ResearchPlan,
    SourceSupport,
    StructuredAnswer,
)
from research_agent.runner import ResearchRunner


@pytest.mark.asyncio
async def test_graph_executes_extract_refinement_loop_and_validates_citations(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    plan = ResearchPlan(
        objective="Review Phase II/III clinical evidence for KRAS G12C inhibitors in NSCLC.",
        sub_questions=["What Phase III trials exist?", "What limitations/resistance are reported?"],
        queries=[
            PlannedQuery(query="KRAS G12C NSCLC Phase III trial", search_depth="basic"),
        ],
    )
    assessments = [
        EvidenceAssessment(
            is_sufficient=False,
            coverage_score=0.5,
            gaps=["Missing resistance mechanism studies"],
            follow_up_queries=[
                PlannedQuery(
                    query="KRAS G12C inhibitor acquired resistance mechanisms", search_depth="basic"
                )
            ],
            rationale="Initial search covered trial efficacy but not resistance mechanisms.",
        ),
        EvidenceAssessment(is_sufficient=True, coverage_score=0.95),
    ]
    answer = StructuredAnswer(
        executive_summary="Sotorasib improved PFS in Phase III [S1], though acquired resistance emerges [S2].",
        findings=[
            CitedFinding(
                claim="Sotorasib demonstrated improved PFS vs docetaxel in NSCLC.",
                evidence_strength="established",
                source_ids=["S1"],
                supporting_quotes=[
                    SourceSupport(
                        source_id="S1",
                        supporting_quote="Median PFS 5.6 months with sotorasib vs 4.5 months with docetaxel",
                    )
                ],
            ),
            CitedFinding(
                claim="Secondary KRAS and bypass pathway mutations drive resistance.",
                evidence_strength="emerging",
                source_ids=["S2"],
                supporting_quotes=[
                    SourceSupport(
                        source_id="S2",
                        supporting_quote="Secondary KRAS mutations and MET amplification mediate resistance",
                    )
                ],
            ),
        ],
        conflicts_and_limitations=["Overall survival benefit remained non-significant [S1]."],
    )

    llm = MockLLMProvider(plan=plan, assessments=assessments, answer=answer)
    search = MockSearchProvider(
        search_batches=[
            [
                RawSearchHit(
                    url="https://clinicaltrials.gov/study/NCT04303780",
                    title="CodeBreaK 200 Phase III",
                    content="Short snippet.",  # triggers selective Tavily Extract
                    score=0.92,
                    published_date="2025-11-01",
                )
            ],
            [
                RawSearchHit(
                    url="https://pubmed.ncbi.nlm.nih.gov/34161704",
                    title="Acquired Resistance to KRAS G12C Inhibition",
                    content="Secondary KRAS mutations and MET amplification mediate resistance. "
                    * 20,
                    score=0.90,
                    published_date="2025-06-01",
                )
            ],
        ],
        extract_map={
            "https://clinicaltrials.gov/study/NCT04303780": [
                "Median PFS 5.6 months with sotorasib vs 4.5 months with docetaxel (HR 0.66)."
            ]
        },
    )

    runner = ResearchRunner(settings=test_settings, llm=llm, search=search)
    out = await runner.run(
        "What clinical trials and resistance mechanisms exist for KRAS G12C inhibitors?",
        profile=pharma_profile,
        budget=ExecutionBudget(max_iterations=2, max_extract_urls=2, max_tavily_credits=10),
    )

    # Verify full adaptive path: 2 search iterations + 1 extract pass + synthesis + citation validation
    assert len(search.search_calls) == 2
    assert len(search.extract_calls) == 1
    assert out["metrics"].iterations == 2
    assert out["metrics"].extract_calls == 1
    assert out["metrics"].token_usage.total_tokens > 0
    assert out["metrics"].tavily_credits > 0
    assert out["response"] is not None
    assert len(out["response"].citations) == 2
    assert out["response"].validation_report.citation_validity_rate == 1.0
    assert out["response"].validation_report.citation_coverage_rate == 1.0
    assert out["response"].validation_report.claim_support_rate == 1.0
    assert out["warnings"] == []
    # Tiered model routing verified: planner/assessor on planner tier, synthesis on synthesis tier
    assert ("ResearchPlan", "planner") in llm.calls
    assert ("EvidenceAssessment", "planner") in llm.calls
    assert ("StructuredAnswer", "synthesis") in llm.calls


@pytest.mark.asyncio
async def test_graph_enforces_max_iterations_cap_and_streams_v2_events(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    plan = ResearchPlan(
        objective="Quick check.",
        sub_questions=["Q1"],
        queries=[PlannedQuery(query="TIGIT NSCLC Phase III")],
    )
    # Assessor would ask for more, but max_iterations=1 must short-circuit without extra LLM call
    assessments = [
        EvidenceAssessment(
            is_sufficient=False,
            follow_up_queries=[PlannedQuery(query="TIGIT follow-up")],
        )
    ]
    answer = StructuredAnswer(
        executive_summary="Phase III TIGIT readouts were mixed [S1].",
        findings=[
            CitedFinding(
                claim="SKYSCRAPER-01 did not meet its primary endpoint.",
                evidence_strength="conflicting",
                source_ids=["S1"],
            )
        ],
    )

    llm = MockLLMProvider(plan=plan, assessments=assessments, answer=answer)
    search = MockSearchProvider(
        search_batches=[
            [
                RawSearchHit(
                    url="https://pubmed.ncbi.nlm.nih.gov/39999999",
                    title="TIGIT NSCLC Readout",
                    content="Detailed summary of TIGIT clinical trials. " * 25,
                    score=0.88,
                )
            ]
        ]
    )

    runner = ResearchRunner(settings=test_settings, llm=llm, search=search)
    events: list[str] = []
    async for part in runner.astream(
        "What is the evidence for TIGIT in NSCLC?",
        profile=pharma_profile,
        budget=ExecutionBudget(max_iterations=1),
    ):
        if part["type"] == "custom":
            events.append(str(part["data"].get("event")))

    assert len(search.search_calls) == 1
    assert (
        "EvidenceAssessment",
        "planner",
    ) not in llm.calls  # short-circuited due to max_iterations=1
    assert "plan_ready" in events
    assert "search_complete" in events
    assert "validation_complete" in events


@pytest.mark.asyncio
async def test_graph_emits_warning_and_preserves_unsupported_finding(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    plan = ResearchPlan(
        objective="Check unsupported quote handling.",
        sub_questions=["Q1"],
        queries=[PlannedQuery(query="KRAS G12C NSCLC")],
    )
    answer = StructuredAnswer(
        executive_summary="Sotorasib showed activity [S1].",
        findings=[
            CitedFinding(
                claim="Sotorasib achieved 99% complete remission.",
                evidence_strength="preliminary",
                source_ids=["S1"],
                supporting_quotes=[
                    SourceSupport(
                        source_id="S1",
                        supporting_quote="Completely fabricated quote that is absent from source text",
                    )
                ],
            )
        ],
    )
    llm = MockLLMProvider(
        plan=plan,
        assessments=[EvidenceAssessment(is_sufficient=True)],
        answer=answer,
    )
    search = MockSearchProvider(
        search_batches=[
            [
                RawSearchHit(
                    url="https://pubmed.ncbi.nlm.nih.gov/36754055",
                    title="CodeBreaK 200",
                    content="Sotorasib improved PFS vs docetaxel in KRAS G12C NSCLC. " * 20,
                    score=0.92,
                )
            ]
        ]
    )

    runner = ResearchRunner(settings=test_settings, llm=llm, search=search)
    out = await runner.run("KRAS G12C NSCLC?", profile=pharma_profile)

    assert ("EvidenceAssessment", "planner") in llm.calls
    assert out["response"] is not None
    assert len(out["response"].findings) == 1
    assert out["response"].findings[0].grounding_status == "unsupported"
    assert out["response"].validation_report.claim_support_rate == 0.0
    assert out["response"].validation_report.unsupported_findings_count == 1
    assert any("claim support rate" in w.lower() for w in out["warnings"])


def test_budget_stop_reason_reports_exact_limit(pharma_profile: DomainProfile) -> None:

    budget = ExecutionBudget(max_iterations=2, max_tavily_credits=8, timeout_seconds=100.0)

    round_msg = _budget_stop_reason(
        {
            "question": "Q",
            "profile": pharma_profile,
            "budget": budget,
            "iteration": 2,
            "metrics": ExecutionMetrics(tavily_credits=3),
            "started_monotonic": time.perf_counter(),
        }
    )
    assert round_msg == "Completed 2/2 search rounds — writing answer."

    credit_msg = _budget_stop_reason(
        {
            "question": "Q",
            "profile": pharma_profile,
            "budget": budget,
            "iteration": 1,
            "metrics": ExecutionMetrics(tavily_credits=8),
            "started_monotonic": time.perf_counter(),
        }
    )
    assert credit_msg is not None
    assert "8/8" in credit_msg
    assert "Tavily credit budget used" in credit_msg

    time_msg = _budget_stop_reason(
        {
            "question": "Q",
            "profile": pharma_profile,
            "budget": budget,
            "iteration": 1,
            "metrics": ExecutionMetrics(tavily_credits=2),
            "started_monotonic": time.perf_counter() - 80.0,
        }
    )
    assert time_msg is not None
    assert "Time budget reached" in time_msg
    assert "/ 100s" in time_msg

    none_msg = _budget_stop_reason(
        {
            "question": "Q",
            "profile": pharma_profile,
            "budget": budget,
            "iteration": 1,
            "metrics": ExecutionMetrics(tavily_credits=2),
            "started_monotonic": time.perf_counter(),
        }
    )
    assert none_msg is None
