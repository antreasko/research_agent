"""Shared offline test fixtures and mock Anthropic/Tavily providers."""

from __future__ import annotations

from typing import TypeVar

import pytest
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from research_agent.config import DomainProfile, Settings, load_profile
from research_agent.models import (
    EvidenceAssessment,
    ExecutedQuery,
    PlannedQuery,
    RawSearchHit,
    ResearchPlan,
    StructuredAnswer,
    TokenUsage,
)
from research_agent.providers.anthropic import LLMResult, ModelTier
from research_agent.providers.tavily import ExtractBatchResult, SearchBatchResult

TModel = TypeVar("TModel", bound=BaseModel)


class MockLLMProvider:
    """Deterministic fake LLMProvider returning scripted Pydantic responses by schema."""

    def __init__(
        self,
        *,
        plan: ResearchPlan,
        assessments: list[EvidenceAssessment],
        answer: StructuredAnswer,
    ) -> None:
        self._plan = plan
        self._assessments = list(assessments)
        self._answer = answer
        self.calls: list[tuple[str, ModelTier]] = []

    async def invoke_structured(
        self,
        schema: type[TModel],
        *,
        system_prefix: str,
        user_content: str,
        tier: ModelTier = "planner",
        config: RunnableConfig | None = None,
    ) -> LLMResult[TModel]:
        del system_prefix, user_content, config
        self.calls.append((schema.__name__, tier))
        usage = TokenUsage(
            input_tokens=400,
            output_tokens=150,
            cache_read_input_tokens=200,
        )
        model_id = "claude-opus-5-5"

        if schema is ResearchPlan:
            return LLMResult(parsed=self._plan, usage=usage, model_id=model_id)  # type: ignore[arg-type]
        if schema is EvidenceAssessment:
            item = (
                self._assessments.pop(0)
                if self._assessments
                else EvidenceAssessment(is_sufficient=True)
            )
            return LLMResult(parsed=item, usage=usage, model_id=model_id)  # type: ignore[arg-type]
        if schema is StructuredAnswer:
            return LLMResult(parsed=self._answer, usage=usage, model_id=model_id)  # type: ignore[arg-type]
        raise AssertionError(f"Unexpected schema requested in MockLLMProvider: {schema}")


class MockSearchProvider:
    """Deterministic fake SearchProvider returning scripted hits and extract chunks."""

    def __init__(
        self,
        *,
        search_batches: list[list[RawSearchHit]],
        extract_map: dict[str, list[str]] | None = None,
    ) -> None:
        self._batches = list(search_batches)
        self._extract_map = extract_map or {}
        self.search_calls: list[list[PlannedQuery]] = []
        self.extract_calls: list[list[str]] = []

    async def search_many(
        self,
        queries: list[PlannedQuery],
        *,
        profile: DomainProfile,
        max_results: int,
        remaining_credit_budget: int,
        session_id: str | None = None,
    ) -> SearchBatchResult:
        del profile, max_results, session_id
        self.search_calls.append(list(queries))
        if remaining_credit_budget <= 0:
            return SearchBatchResult(warnings=["Tavily credit budget exhausted."])
        hits = self._batches.pop(0) if self._batches else []
        credits = min(
            remaining_credit_budget, sum(2 if q.search_depth == "advanced" else 1 for q in queries)
        )
        executed = [
            ExecutedQuery(
                operation="search",
                query=q.query,
                search_depth=q.search_depth,
                domain_mode=q.domain_mode,
                result_count=len(hits),
                credits_used=1,
                latency_ms=12.0,
            )
            for q in queries
        ]
        return SearchBatchResult(
            hits=hits,
            executed_queries=executed,
            credits_used=credits,
        )

    async def extract_urls(
        self,
        urls: list[str],
        *,
        query: str,
        chunks_per_source: int = 3,
        extract_depth: str = "basic",
        remaining_credit_budget: int = 5,
        session_id: str | None = None,
    ) -> ExtractBatchResult:
        del query, chunks_per_source, extract_depth, session_id
        self.extract_calls.append(list(urls))
        if remaining_credit_budget <= 0:
            return ExtractBatchResult(warnings=["Skipped extract due to budget."])
        matched = {u: self._extract_map[u] for u in urls if u in self._extract_map}
        return ExtractBatchResult(
            extracted_by_url=matched,
            executed_query=ExecutedQuery(
                operation="extract",
                query=f"extract({len(urls)} urls)",
                result_count=len(matched),
                credits_used=1 if matched else 0,
                latency_ms=15.0,
            ),
            credits_used=1 if matched else 0,
        )


@pytest.fixture
def pharma_profile() -> DomainProfile:
    return load_profile("pharma")


@pytest.fixture
def test_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for key in (
        "DEFAULT_MAX_ITERATIONS",
        "DEFAULT_MAX_RESULTS_PER_QUERY",
        "DEFAULT_MAX_TAVILY_CREDITS",
        "DEFAULT_TIMEOUT_SECONDS",
        "ANTHROPIC_PLANNER_MODEL",
        "ANTHROPIC_SYNTHESIS_MODEL",
        "ANTHROPIC_EVAL_MODEL",
        "ANTHROPIC_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        ANTHROPIC_API_KEY="sk-ant-test",  # type: ignore[arg-type]
        TAVILY_API_KEY="tvly-test",  # type: ignore[arg-type]
        LANGFUSE_PUBLIC_KEY=None,
        LANGFUSE_SECRET_KEY=None,
        ENABLE_CACHE=True,
    )
