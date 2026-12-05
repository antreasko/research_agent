"""Offline CLI tests verifying Rich streaming output, JSON output, thorough defaults, and hard timeout."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError
from tests.conftest import MockLLMProvider, MockSearchProvider
from typer.testing import CliRunner

from research_agent import cli
from research_agent.config import ExecutionBudget, Settings
from research_agent.models import (
    CitedFinding,
    EvidenceAssessment,
    PlannedQuery,
    RawSearchHit,
    ResearchPlan,
    StructuredAnswer,
)
from research_agent.runner import ResearchRunner

cli_runner = CliRunner()


def _mock_runner(settings: Settings) -> ResearchRunner:
    plan = ResearchPlan(
        objective="Evaluate Phase III KRAS G12C NSCLC evidence.",
        sub_questions=["What Phase III trials exist?"],
        queries=[PlannedQuery(query="KRAS G12C NSCLC Phase III")],
    )
    answer = StructuredAnswer(
        executive_summary="Sotorasib improved PFS in CodeBreaK 200 [S1].",
        findings=[
            CitedFinding(
                claim="Sotorasib achieved superior PFS vs docetaxel.",
                evidence_strength="established",
                source_ids=["S1"],
            )
        ],
    )
    llm = MockLLMProvider(
        plan=plan,
        assessments=[EvidenceAssessment(is_sufficient=True, coverage_score=0.95)],
        answer=answer,
    )
    search = MockSearchProvider(
        search_batches=[
            [
                RawSearchHit(
                    url="https://pubmed.ncbi.nlm.nih.gov/36754055",
                    title="CodeBreaK 200 Phase III Trial",
                    content="Sotorasib improved PFS vs docetaxel in KRAS G12C NSCLC. " * 15,
                    score=0.92,
                    published_date="2025-04-01",
                )
            ]
        ]
    )
    return ResearchRunner(settings=settings, llm=llm, search=search)


def test_budget_enforces_adaptive_defaults() -> None:
    budget = ExecutionBudget()
    assert budget.max_results_per_query == 5
    assert budget.max_queries_per_iter == 2
    assert budget.max_iterations == 2
    assert budget.max_extract_urls == 1
    assert budget.max_tavily_credits == 8
    assert budget.timeout_seconds == 300.0
    with pytest.raises(ValidationError):
        ExecutionBudget(max_results_per_query=0)


def test_cli_streams_rich_output_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    monkeypatch.setattr(cli, "_create_runner", lambda _s: _mock_runner(test_settings))
    result = cli_runner.invoke(
        cli.app,
        ["What are the latest Phase III KRAS G12C trials?", "--show-evidence"],
    )
    assert result.exit_code == 0, result.output
    assert "Results/query: 5" in result.output
    assert "Timeout: 300s" in result.output
    assert "Research Plan" in result.output
    assert "Executive Summary" in result.output
    assert "Verified References" in result.output
    assert "pubmed.ncbi.nlm.nih.gov" in result.output
    assert "Execution Metrics" in result.output


def test_cli_json_output_is_valid_and_grounded(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    monkeypatch.setattr(cli, "_create_runner", lambda _s: _mock_runner(test_settings))
    result = cli_runner.invoke(
        cli.app,
        ["KRAS G12C trials", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["response"]["validation_report"]["citation_validity_rate"] == 1.0
    assert len(payload["response"]["citations"]) == 1
    assert payload["response"]["citations"][0]["url"] == "https://pubmed.ncbi.nlm.nih.gov/36754055"


def test_cli_enforces_hard_timeout(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    async def _slow_stream(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(5.0)

    monkeypatch.setattr(cli, "_create_runner", lambda _s: _mock_runner(test_settings))
    monkeypatch.setattr(cli, "_run_streaming", _slow_stream)

    result = cli_runner.invoke(cli.app, ["KRAS trials", "--timeout", "0.05"])
    assert result.exit_code == 124
    assert "timed out" in result.output.lower()
