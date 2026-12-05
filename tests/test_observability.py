"""Offline unit tests for optional Langfuse v5 observability and Tavily/LangGraph tracing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from tests.conftest import MockLLMProvider, MockSearchProvider

from research_agent.config import DomainProfile, ExecutionBudget, Settings
from research_agent.models import (
    CitedFinding,
    EvidenceAssessment,
    PlannedQuery,
    RawSearchHit,
    ResearchPlan,
    StructuredAnswer,
)
from research_agent.observability.langfuse import ObservabilityManager, _mask_sensitive_payload
from research_agent.providers.tavily import TavilyService
from research_agent.runner import ResearchRunner


class _FakeObservation:
    def __init__(self, name: str, as_type: str, input_data: Any, metadata: Any) -> None:
        self.name = name
        self.as_type = as_type
        self.input_data = input_data
        self.metadata = metadata
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.observations: list[_FakeObservation] = []
        self.flushed = 0

    @contextmanager
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: str = "span",
        input: Any = None,
        metadata: Any = None,
    ) -> Iterator[_FakeObservation]:
        obs = _FakeObservation(name=name, as_type=as_type, input_data=input, metadata=metadata)
        self.observations.append(obs)
        yield obs

    def get_current_trace_id(self) -> str:
        return "trace-abc123"

    def get_trace_url(self, *, trace_id: str | None = None) -> str:
        return f"https://cloud.langfuse.com/trace/{trace_id}"

    def flush(self) -> None:
        self.flushed += 1


class _RecordingCallback(BaseCallbackHandler):
    def __init__(self) -> None:
        self.seen_chains: list[str] = []

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, inputs, kwargs
        self.seen_chains.append(name or "chain")


class _StubTavilyClient:
    async def search(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {
            "results": [
                {
                    "url": "https://pubmed.ncbi.nlm.nih.gov/11111/",
                    "title": "Trial",
                    "content": "PFS improved.",
                    "score": 0.9,
                }
            ],
            "usage": {"credits": 2},
        }

    async def extract(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "results": [{"url": kwargs["urls"][0], "raw_content": "Extracted passage."}],
            "failed_results": [],
            "usage": {"credits": 1},
        }


def test_observability_is_noop_when_unconfigured(test_settings: Settings) -> None:
    obs = ObservabilityManager(test_settings)
    assert obs.enabled is False
    with obs.start_research_trace(
        question="test",
        request_id="req-1",
        profile_name="pharma",
        budget=ExecutionBudget(),
    ) as handle:
        assert handle.trace_id is None
        assert handle.trace_url is None
        assert handle.callbacks == []


def test_mask_sensitive_payload_redacts_nested_strings() -> None:
    masked = _mask_sensitive_payload(data={"q": "secret", "items": ["a", 42]})
    assert masked == {"q": "[redacted:6 chars]", "items": ["[redacted:1 chars]", 42]}


@pytest.mark.asyncio
async def test_runner_traces_langgraph_and_attaches_langfuse_trace_url(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    fake_client = _FakeLangfuseClient()
    cb = _RecordingCallback()
    propagated: list[dict[str, Any]] = []

    @contextmanager
    def _fake_propagate(**kwargs: Any) -> Iterator[None]:
        propagated.append(kwargs)
        yield

    obs = ObservabilityManager(
        test_settings,
        client=fake_client,
        callback_factory=lambda: cb,
        propagate_fn=_fake_propagate,
    )

    plan = ResearchPlan(
        objective="Check NSCLC trial.",
        sub_questions=["Q1"],
        queries=[PlannedQuery(query="NSCLC Phase III")],
    )
    answer = StructuredAnswer(
        executive_summary="Positive Phase III readout [S1].",
        findings=[
            CitedFinding(
                claim="Improved PFS in NSCLC.",
                evidence_strength="established",
                source_ids=["S1"],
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
                    title="NSCLC Phase III",
                    content="Detailed trial summary. " * 25,
                    score=0.92,
                )
            ]
        ]
    )

    runner = ResearchRunner(settings=test_settings, llm=llm, search=search, observability=obs)
    out = await runner.run("NSCLC Phase III?", profile=pharma_profile, budget=ExecutionBudget())

    assert out["metrics"].trace_id == "trace-abc123"
    assert out["metrics"].trace_url == "https://cloud.langfuse.com/trace/trace-abc123"
    assert fake_client.flushed == 1
    assert len(cb.seen_chains) > 0  # LangGraph callback received node spans
    assert propagated and propagated[0]["trace_name"] == "scientific-research-run"

    root_obs = fake_client.observations[0]
    assert root_obs.name == "scientific-research-run"
    assert root_obs.as_type == "agent"
    assert root_obs.updates[-1]["usage_details"]["tavily_credits"] == out["metrics"].tavily_credits
    assert root_obs.updates[-1]["usage_details"]["cache_read_input_tokens"] > 0


@pytest.mark.asyncio
async def test_tavily_service_records_search_and_extract_tool_spans_with_credits(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    fake_client = _FakeLangfuseClient()
    obs = ObservabilityManager(test_settings, client=fake_client)
    service = TavilyService(test_settings, client=_StubTavilyClient(), observability=obs)

    await service.search_many(
        [PlannedQuery(query="KRAS Phase III", search_depth="advanced")],
        profile=pharma_profile,
        max_results=5,
        remaining_credit_budget=5,
    )
    await service.extract_urls(
        ["https://pubmed.ncbi.nlm.nih.gov/11111/"],
        query="PFS",
        remaining_credit_budget=5,
    )

    names = [o.name for o in fake_client.observations]
    assert names == ["tavily.search", "tavily.extract"]
    assert fake_client.observations[0].as_type == "tool"
    assert fake_client.observations[0].updates[-1]["usage_details"] == {"tavily_credits": 2}
    assert fake_client.observations[1].updates[-1]["usage_details"] == {"tavily_credits": 1}
