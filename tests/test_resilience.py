"""Unit tests for TavilyService retries, Retry-After handling, TTL caching, and budget guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from research_agent.config import DomainProfile, Settings
from research_agent.models import PlannedQuery
from research_agent.providers.anthropic import AnthropicProvider
from research_agent.providers.tavily import TavilyService


class _FakeRateLimitError(Exception):
    def __init__(self, retry_after: str = "0.01") -> None:
        super().__init__("429 Too Many Requests")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers={"Retry-After": retry_after})


class _FlakyTavilyClient:
    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.search_calls = 0
        self.extract_calls = 0
        self.last_search_kwargs: dict[str, Any] = {}

    async def search(self, **kwargs: Any) -> dict[str, Any]:
        self.search_calls += 1
        self.last_search_kwargs = kwargs
        if self.search_calls <= self.fail_times:
            raise _FakeRateLimitError(retry_after="0.01")
        return {
            "results": [
                {
                    "url": "https://pubmed.ncbi.nlm.nih.gov/99999/",
                    "title": "KRAS Trial",
                    "content": "ORR was 43% in Phase II.",
                    "score": 0.91,
                    "published_date": "2026-08-01",
                }
            ],
            "usage": {"credits": 1},
        }

    async def extract(self, **kwargs: Any) -> dict[str, Any]:
        self.extract_calls += 1
        return {
            "results": [
                {
                    "url": kwargs["urls"][0],
                    "raw_content": "Chunk 1 [...] Chunk 2",
                }
            ],
            "failed_results": [],
            "usage": {"credits": 1},
        }


@pytest.mark.asyncio
async def test_tavily_retries_on_429_and_caches_subsequent_calls(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    fake_client = _FlakyTavilyClient(fail_times=1)
    service = TavilyService(test_settings, client=fake_client, max_retries=3)

    q = PlannedQuery(query="KRAS G12C NSCLC Phase 2", search_depth="basic", domain_mode="prefer")
    first = await service.search_many(
        [q],
        profile=pharma_profile,
        max_results=5,
        remaining_credit_budget=5,
        session_id="req-1",
    )
    assert fake_client.search_calls == 2  # 1 failure + 1 retry success
    assert first.credits_used == 1
    assert first.cache_hits == 0
    assert len(first.hits) == 1
    assert fake_client.last_search_kwargs["include_domains_mode"] == "prefer"
    assert fake_client.last_search_kwargs["include_published_date"] is True
    assert fake_client.last_search_kwargs["include_usage"] is True

    # Identical query should hit the TTL cache with 0 API calls and 0 credits
    second = await service.search_many(
        [q],
        profile=pharma_profile,
        max_results=5,
        remaining_credit_budget=5,
        session_id="req-2",
    )
    assert fake_client.search_calls == 2
    assert second.credits_used == 0
    assert second.cache_hits == 1
    assert len(second.hits) == 1


@pytest.mark.asyncio
async def test_tavily_downgrades_or_skips_when_credit_budget_is_tight(
    test_settings: Settings,
    pharma_profile: DomainProfile,
) -> None:
    fake_client = _FlakyTavilyClient(fail_times=0)
    service = TavilyService(test_settings, client=fake_client)

    queries = [
        PlannedQuery(query="q1 advanced", search_depth="advanced"),
        PlannedQuery(query="q2 basic", search_depth="basic"),
    ]
    batch = await service.search_many(
        queries,
        profile=pharma_profile,
        max_results=5,
        remaining_credit_budget=1,
    )
    assert fake_client.search_calls == 1
    assert fake_client.last_search_kwargs["search_depth"] == "basic"
    assert len(batch.warnings) == 2  # 1 downgrade warning + 1 skipped query warning


@pytest.mark.asyncio
async def test_tavily_extract_splits_reranked_chunks(test_settings: Settings) -> None:
    fake_client = _FlakyTavilyClient(fail_times=0)
    service = TavilyService(test_settings, client=fake_client)
    res = await service.extract_urls(
        ["https://clinicaltrials.gov/study/NCT05000001"],
        query="NSCLC endpoints",
        chunks_per_source=3,
        remaining_credit_budget=3,
    )
    assert res.credits_used == 1
    assert res.extracted_by_url["https://clinicaltrials.gov/study/NCT05000001"] == [
        "Chunk 1",
        "Chunk 2",
    ]


class _ZeroUsageExtractClient(_FlakyTavilyClient):
    async def extract(self, **kwargs: Any) -> dict[str, Any]:
        payload = await super().extract(**kwargs)
        payload["usage"] = {"credits": 0}
        return payload


@pytest.mark.asyncio
async def test_tavily_extract_never_records_fewer_credits_than_published_rate(
    test_settings: Settings,
) -> None:
    service = TavilyService(test_settings, client=_ZeroUsageExtractClient(fail_times=0))
    res = await service.extract_urls(
        ["https://clinicaltrials.gov/study/NCT05000001"],
        query="NSCLC endpoints",
        chunks_per_source=3,
        remaining_credit_budget=3,
    )
    assert res.credits_used == 1
    assert res.executed_query is not None
    assert res.executed_query.credits_used == 1


def test_anthropic_provider_model_config_and_timeout(test_settings: Settings) -> None:
    provider = AnthropicProvider(test_settings)
    planner = provider.get_chat_model("planner")
    synth = provider.get_chat_model("synthesis")
    assert planner.model == "claude-opus-5-5"
    assert synth.model == "claude-sonnet-5-5"
    assert planner.temperature is None
    assert synth.temperature is None
    assert planner.reasoning_effort == "low"
    assert synth.reasoning_effort == "medium"
    assert planner.default_request_timeout == 180.0
    assert synth.default_request_timeout == 180.0
