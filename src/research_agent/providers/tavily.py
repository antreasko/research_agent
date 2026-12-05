"""Async Tavily Search and Extract service with bounded concurrency, retries, caching, and credit accounting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import structlog
from cachetools import TTLCache
from tavily import AsyncTavilyClient

from research_agent.config import DomainProfile, Settings
from research_agent.models import ExecutedQuery, PlannedQuery, RawSearchHit
from research_agent.observability.langfuse import ObservabilityManager
from research_agent.providers._common import call_with_retries

logger = structlog.get_logger(__name__)

CACHE_TTL_SECONDS = 900
CACHE_MAX_SIZE = 256


@dataclass
class SearchBatchResult:
    """Aggregated outcome of executing a parallel batch of Tavily searches."""

    hits: list[RawSearchHit] = field(default_factory=list)
    executed_queries: list[ExecutedQuery] = field(default_factory=list)
    credits_used: int = 0
    cache_hits: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractBatchResult:
    """Aggregated outcome of a Tavily Extract batch call."""

    extracted_by_url: dict[str, list[str]] = field(default_factory=dict)
    executed_query: ExecutedQuery | None = None
    credits_used: int = 0
    cache_hits: int = 0
    warnings: list[str] = field(default_factory=list)


class SearchProvider(Protocol):
    """Protocol implemented by TavilyService and mocked in offline tests."""

    async def search_many(
        self,
        queries: list[PlannedQuery],
        *,
        profile: DomainProfile,
        max_results: int,
        remaining_credit_budget: int,
        session_id: str | None = None,
    ) -> SearchBatchResult:
        """Execute a batch of search queries within the remaining credit budget."""
        ...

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
        """Extract query-reranked content chunks from a list of URLs."""
        ...


def _split_chunks(raw_content: str) -> list[str]:
    if not raw_content:
        return []
    parts = [part.strip() for part in raw_content.split("[...]") if part.strip()]
    return parts if parts else [raw_content.strip()]


def _build_executed_query(
    *,
    operation: Literal["search", "extract"],
    query: str,
    search_depth: str,
    started_at: float,
    domain_mode: str = "n/a",
    time_range: str | None = None,
    result_count: int = 0,
    credits_used: int = 0,
    cached: bool = False,
    error: str | None = None,
) -> tuple[ExecutedQuery, float]:
    latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
    audit = ExecutedQuery(
        operation=operation,
        query=query,
        search_depth=search_depth,
        domain_mode=domain_mode,
        time_range=time_range,
        result_count=result_count,
        credits_used=credits_used,
        latency_ms=latency_ms,
        cached=cached,
        error=error,
    )
    return audit, latency_ms


class TavilyService:
    """Async Tavily Search/Extract client with concurrency, retry, caching, and credit tracking."""

    def __init__(
        self,
        settings: Settings,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        observability: ObservabilityManager | None = None,
        max_retries: int = 3,
    ) -> None:
        """Initialize the async Tavily client, concurrency semaphore, TTL caches, and tracer."""
        self._settings = settings
        self._max_retries = max_retries
        self._observability = observability or ObservabilityManager(settings)
        self._semaphore = asyncio.Semaphore(settings.tavily_max_concurrency)
        self._search_cache: TTLCache[str, dict[str, Any]] | None = (
            TTLCache(maxsize=CACHE_MAX_SIZE, ttl=CACHE_TTL_SECONDS)
            if settings.enable_cache
            else None
        )
        self._extract_cache: TTLCache[str, dict[str, Any]] | None = (
            TTLCache(maxsize=CACHE_MAX_SIZE, ttl=CACHE_TTL_SECONDS)
            if settings.enable_cache
            else None
        )

        if client is not None:
            self._client = client
        else:
            key = api_key or (
                settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else None
            )
            self._client = AsyncTavilyClient(api_key=key)

    @staticmethod
    def _cache_key(prefix: str, payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]
        return f"{prefix}:{digest}"

    async def _call_with_retries(self, fn: Any, **kwargs: Any) -> dict[str, Any]:
        async def _once() -> dict[str, Any]:
            async with self._semaphore:
                return await asyncio.wait_for(
                    fn(**kwargs),
                    timeout=self._settings.tavily_timeout_seconds,
                )

        return await call_with_retries(
            _once,
            max_retries=self._max_retries,
            log_event="tavily_retry",
            extra_statuses=(434,),
            base_delay=0.6,
            max_delay=8.0,
        )

    async def _search_one(
        self,
        planned: PlannedQuery,
        *,
        profile: DomainProfile,
        max_results: int,
        session_id: str | None,
    ) -> tuple[list[RawSearchHit], ExecutedQuery, int, bool, str | None]:
        t0 = time.perf_counter()
        depth = planned.search_depth
        time_window = planned.time_range or planned.start_date
        params: dict[str, Any] = {
            "query": planned.query,
            "search_depth": depth,
            "topic": "general",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
            "include_usage": True,
            "include_published_date": True,
            "filter_by_published_date": False,
            "timeout": self._settings.tavily_timeout_seconds,
        }
        if depth != "ultra-fast":
            params["chunks_per_source"] = 3

        if planned.time_range:
            params["time_range"] = planned.time_range
        elif planned.start_date:
            params["start_date"] = planned.start_date

        # Apply domain policy carefully: Tavily returns 400 if include_domains_mode is set without include_domains.
        if planned.domain_mode != "open" and profile.trusted_domains:
            params["include_domains"] = list(profile.trusted_domains)
            params["include_domains_mode"] = planned.domain_mode
        if profile.exclude_domains:
            params["exclude_domains"] = list(profile.exclude_domains)

        cache_key = self._cache_key("search", params)
        if self._search_cache is not None and cache_key in self._search_cache:
            hits = self._parse_search_hits(self._search_cache[cache_key], planned.query)
            audit, _ = _build_executed_query(
                operation="search",
                query=planned.query,
                search_depth=depth,
                started_at=t0,
                domain_mode=planned.domain_mode,
                time_range=time_window,
                result_count=len(hits),
                cached=True,
            )
            return hits, audit, 0, True, None

        call_params = dict(params)
        if session_id:
            call_params["session_id"] = session_id

        with self._observability.trace_tool(
            name="tavily.search",
            input_data={
                "query": planned.query,
                "search_depth": depth,
                "domain_mode": planned.domain_mode,
                "time_range": time_window,
                "max_results": max_results,
            },
        ) as span:
            try:
                payload = await self._call_with_retries(self._client.search, **call_params)
            except Exception as exc:
                err_msg = f"Tavily search failed for '{planned.query}': {type(exc).__name__}: {exc}"
                logger.warning("tavily_search_error", query=planned.query, error=str(exc))
                audit, latency_ms = _build_executed_query(
                    operation="search",
                    query=planned.query,
                    search_depth=depth,
                    started_at=t0,
                    domain_mode=planned.domain_mode,
                    time_range=time_window,
                    error=str(exc),
                )
                span.finish(metadata={"latency_ms": latency_ms, "cached": False}, error=str(exc))
                return [], audit, 0, False, err_msg

            if self._search_cache is not None:
                self._search_cache[cache_key] = payload

            hits = self._parse_search_hits(payload, planned.query)
            default_credits = 2 if depth == "advanced" else 1
            usage = payload.get("usage") if isinstance(payload, dict) else None
            credits = (
                int(usage.get("credits", default_credits))
                if isinstance(usage, dict)
                else default_credits
            )
            audit, latency_ms = _build_executed_query(
                operation="search",
                query=planned.query,
                search_depth=depth,
                started_at=t0,
                domain_mode=planned.domain_mode,
                time_range=time_window,
                result_count=len(hits),
                credits_used=credits,
            )
            span.finish(
                output={"result_count": len(hits), "urls": [h.url for h in hits[:5]]},
                metadata={"latency_ms": latency_ms, "cached": False, "tavily_credits": credits},
                usage_details={"tavily_credits": credits},
            )

        return hits, audit, credits, False, None

    @staticmethod
    def _parse_search_hits(payload: dict[str, Any], query: str) -> list[RawSearchHit]:
        raw_results = payload.get("results", []) if isinstance(payload, dict) else []
        hits: list[RawSearchHit] = []
        for item in raw_results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            hits.append(
                RawSearchHit(
                    url=str(item["url"]),
                    title=str(item.get("title") or "Untitled"),
                    content=str(item.get("content") or ""),
                    score=float(item.get("score") or 0.0),
                    published_date=item.get("published_date"),
                    query=query,
                )
            )
        return hits

    async def search_many(
        self,
        queries: list[PlannedQuery],
        *,
        profile: DomainProfile,
        max_results: int,
        remaining_credit_budget: int,
        session_id: str | None = None,
    ) -> SearchBatchResult:
        """Execute up to N queries concurrently while enforcing the remaining credit budget."""
        result = SearchBatchResult()
        if not queries or remaining_credit_budget <= 0:
            if queries and remaining_credit_budget <= 0:
                result.warnings.append(
                    "Tavily credit budget exhausted before executing planned searches."
                )
            return result

        # Pre-trim queries against worst-case credit cost (2 for advanced, 1 otherwise).
        allowed: list[PlannedQuery] = []
        projected = 0
        for q in queries:
            cost = 2 if q.search_depth == "advanced" else 1
            if projected + cost > remaining_credit_budget:
                if q.search_depth == "advanced" and projected + 1 <= remaining_credit_budget:
                    allowed.append(q.model_copy(update={"search_depth": "basic"}))
                    projected += 1
                    result.warnings.append(
                        f"Downgraded search depth to 'basic' for '{q.query}' to stay within credit budget."
                    )
                else:
                    result.warnings.append(
                        f"Skipped query '{q.query}' to stay within Tavily credit budget."
                    )
                continue
            allowed.append(q)
            projected += cost

        if not allowed:
            return result

        outcomes = await asyncio.gather(
            *[
                self._search_one(
                    q,
                    profile=profile,
                    max_results=max_results,
                    session_id=session_id,
                )
                for q in allowed
            ]
        )

        for hits, audit, credits, was_cached, warning in outcomes:
            result.hits.extend(hits)
            result.executed_queries.append(audit)
            result.credits_used += credits
            if was_cached:
                result.cache_hits += 1
            if warning:
                result.warnings.append(warning)

        return result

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
        """Selectively extract query-reranked chunks from up to 20 URLs."""
        batch = ExtractBatchResult()
        clean_urls = [u for u in dict.fromkeys(urls) if u][:20]
        if not clean_urls:
            return batch

        min_credits = 2 if extract_depth == "advanced" else 1
        if remaining_credit_budget < min_credits:
            batch.warnings.append("Skipped Tavily Extract due to remaining credit budget.")
            return batch

        t0 = time.perf_counter()
        cache_key = self._cache_key(
            "extract",
            {
                "urls": clean_urls,
                "query": query,
                "chunks_per_source": chunks_per_source,
                "extract_depth": extract_depth,
            },
        )
        extract_label = f"extract({len(clean_urls)} urls)"
        if self._extract_cache is not None and cache_key in self._extract_cache:
            batch.extracted_by_url = self._parse_extract_results(self._extract_cache[cache_key])
            batch.cache_hits = 1
            batch.executed_query, _ = _build_executed_query(
                operation="extract",
                query=extract_label,
                search_depth=extract_depth,
                started_at=t0,
                result_count=len(batch.extracted_by_url),
                cached=True,
            )
            return batch

        params: dict[str, Any] = {
            "urls": clean_urls,
            "query": query,
            "chunks_per_source": max(1, min(5, chunks_per_source)),
            "extract_depth": extract_depth,
            "format": "markdown",
            "include_usage": True,
            "timeout": self._settings.tavily_timeout_seconds,
        }
        if session_id:
            params["session_id"] = session_id

        with self._observability.trace_tool(
            name="tavily.extract",
            input_data={
                "urls": clean_urls,
                "query": query,
                "extract_depth": extract_depth,
                "chunks_per_source": chunks_per_source,
            },
        ) as span:
            try:
                payload = await self._call_with_retries(self._client.extract, **params)
            except Exception as exc:
                warn = f"Tavily extract failed for {len(clean_urls)} URL(s): {type(exc).__name__}: {exc}"
                logger.warning("tavily_extract_error", urls=clean_urls, error=str(exc))
                batch.warnings.append(warn)
                batch.executed_query, latency_ms = _build_executed_query(
                    operation="extract",
                    query=extract_label,
                    search_depth=extract_depth,
                    started_at=t0,
                    error=str(exc),
                )
                span.finish(metadata={"latency_ms": latency_ms, "cached": False}, error=str(exc))
                return batch

            if self._extract_cache is not None:
                self._extract_cache[cache_key] = payload

            batch.extracted_by_url = self._parse_extract_results(payload)
            usage = payload.get("usage") if isinstance(payload, dict) else None
            successful = len(batch.extracted_by_url)
            unit = 2 if extract_depth == "advanced" else 1
            # Published rate: `unit` credits per started block of 5 successful URLs. Tavily's usage
            # field can report 0 for small batches, so never record less than the published rate.
            estimated = ((successful + 4) // 5) * unit
            reported = int(usage.get("credits", 0)) if isinstance(usage, dict) else 0
            credits = max(reported, estimated)

            batch.credits_used = credits
            batch.executed_query, latency_ms = _build_executed_query(
                operation="extract",
                query=extract_label,
                search_depth=extract_depth,
                started_at=t0,
                result_count=successful,
                credits_used=credits,
            )
            span.finish(
                output={"extracted_count": successful},
                metadata={"latency_ms": latency_ms, "cached": False, "tavily_credits": credits},
                usage_details={"tavily_credits": credits},
            )
        failed = payload.get("failed_results", []) if isinstance(payload, dict) else []
        if failed:
            batch.warnings.append(
                f"Tavily extract could not retrieve {len(failed)} of {len(clean_urls)} URL(s); continuing with search snippets."
            )

        return batch

    @staticmethod
    def _parse_extract_results(payload: dict[str, Any]) -> dict[str, list[str]]:
        extracted: dict[str, list[str]] = {}
        results = payload.get("results", []) if isinstance(payload, dict) else []
        for item in results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            raw = str(item.get("raw_content") or "")
            chunks = _split_chunks(raw)
            if chunks:
                extracted[str(item["url"])] = chunks
        return extracted
