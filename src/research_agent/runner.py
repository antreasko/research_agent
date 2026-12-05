"""Public async runner facade shared by CLI, Streamlit UI, and evaluation suite."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.runnables import RunnableConfig

from research_agent.config import (
    DomainProfile,
    ExecutionBudget,
    Settings,
    get_settings,
    load_profile,
)
from research_agent.graph.builder import build_research_graph
from research_agent.graph.state import ResearchInput, ResearchOutput
from research_agent.models import ExecutionMetrics
from research_agent.observability.langfuse import ObservabilityManager, TraceHandle
from research_agent.providers.anthropic import AnthropicProvider, LLMProvider
from research_agent.providers.tavily import SearchProvider, TavilyService


def _merge_callbacks(config: RunnableConfig | None, callbacks: list[Any]) -> RunnableConfig:
    """Merge Langfuse callbacks cleanly with any caller-supplied RunnableConfig."""
    merged: dict[str, Any] = dict(config) if config else {}
    if not callbacks:
        return merged  # type: ignore[return-value]
    existing = merged.get("callbacks")
    if isinstance(existing, list):
        merged["callbacks"] = [*existing, *callbacks]
    elif existing is not None:
        merged["callbacks"] = [existing, *callbacks]
    else:
        merged["callbacks"] = list(callbacks)
    return merged  # type: ignore[return-value]


def _stamp_trace(metrics: ExecutionMetrics, handle: TraceHandle) -> ExecutionMetrics:
    if not handle.trace_id and not handle.trace_url:
        return metrics
    return metrics.model_copy(
        update={
            "trace_id": handle.trace_id or metrics.trace_id,
            "trace_url": handle.trace_url or metrics.trace_url,
        }
    )


def _finalize_trace(handle: TraceHandle, output: dict[str, Any]) -> None:
    """Record summary output, citation quality, tokens, and Tavily credits on the root span."""
    metrics = output.get("metrics")
    response = output.get("response")
    summary_meta: dict[str, Any] = {}
    usage_details: dict[str, int] = {}

    if isinstance(metrics, ExecutionMetrics):
        summary_meta["iterations"] = metrics.iterations
        summary_meta["search_calls"] = metrics.search_calls
        summary_meta["extract_calls"] = metrics.extract_calls
        summary_meta["cache_hits"] = metrics.cache_hits
        summary_meta["tavily_credits"] = metrics.tavily_credits
        summary_meta["total_latency_ms"] = metrics.total_latency_ms
        usage_details = {
            "tavily_credits": metrics.tavily_credits,
            "input_tokens": metrics.token_usage.input_tokens,
            "output_tokens": metrics.token_usage.output_tokens,
            "cache_read_input_tokens": metrics.token_usage.cache_read_input_tokens,
            "cache_creation_input_tokens": metrics.token_usage.cache_creation_input_tokens,
        }

    out_payload: dict[str, Any] = {}
    if response is not None:
        out_payload = {
            "executive_summary": response.executive_summary_markdown,
            "findings_count": len(response.findings),
            "citations_count": len(response.citations),
            "insufficient_evidence": response.insufficient_evidence,
        }
        summary_meta["citation_validity_rate"] = response.validation_report.citation_validity_rate
        summary_meta["citation_coverage_rate"] = response.validation_report.citation_coverage_rate
        summary_meta["claim_support_rate"] = response.validation_report.claim_support_rate
        summary_meta["unsupported_findings_count"] = (
            response.validation_report.unsupported_findings_count
        )
        summary_meta["authoritative_source_ratio"] = (
            response.validation_report.authoritative_source_ratio
        )

    handle.finish(output=out_payload, metadata=summary_meta, usage_details=usage_details)


class ResearchRunner:
    """Async facade for running and streaming the research graph."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm: LLMProvider | None = None,
        search: SearchProvider | None = None,
        observability: ObservabilityManager | None = None,
    ) -> None:
        """Initialize providers, optional observability, and the compiled LangGraph workflow."""
        self._settings = settings or get_settings()
        self._observability = observability or ObservabilityManager(self._settings)
        if llm is None or search is None:
            anthropic_key, tavily_key = self._settings.require_api_keys()
            self._llm: LLMProvider = llm or AnthropicProvider(self._settings, api_key=anthropic_key)
            self._search: SearchProvider = search or TavilyService(
                self._settings,
                api_key=tavily_key,
                observability=self._observability,
            )
        else:
            self._llm = llm
            self._search = search

        self._graph = build_research_graph(llm=self._llm, search=self._search)

    def _prepare_input(
        self,
        question: str,
        *,
        profile_name: str | None = None,
        profile: DomainProfile | None = None,
        budget: ExecutionBudget | None = None,
        request_id: str | None = None,
    ) -> ResearchInput:
        """Validate the research question and assemble the graph's initial ResearchInput.

        Raises:
            ValueError: If `question` is empty or exceeds `settings.max_question_chars`.
        """
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Research question must not be empty.")
        if len(cleaned) > self._settings.max_question_chars:
            raise ValueError(
                f"Research question exceeds maximum length of {self._settings.max_question_chars} characters."
            )

        resolved_profile = profile or load_profile(profile_name or self._settings.default_profile)
        resolved_budget = budget or self._settings.default_budget()
        return {
            "question": cleaned,
            "profile": resolved_profile,
            "budget": resolved_budget,
            "request_id": request_id or str(uuid.uuid4()),
            "started_monotonic": time.perf_counter(),
        }

    async def run(
        self,
        question: str,
        *,
        profile_name: str | None = None,
        profile: DomainProfile | None = None,
        budget: ExecutionBudget | None = None,
        request_id: str | None = None,
        config: RunnableConfig | None = None,
    ) -> ResearchOutput:
        """Execute the full research graph inside an optional Langfuse root trace."""
        payload = self._prepare_input(
            question,
            profile_name=profile_name,
            profile=profile,
            budget=budget,
            request_id=request_id,
        )
        timeout = payload["budget"].timeout_seconds
        with self._observability.start_research_trace(
            question=payload["question"],
            request_id=payload["request_id"],
            profile_name=payload["profile"].name,
            budget=payload["budget"],
        ) as trace_handle:
            run_config = _merge_callbacks(config, trace_handle.callbacks)
            try:
                result: ResearchOutput = await asyncio.wait_for(
                    self._graph.ainvoke(payload, config=run_config),
                    timeout=timeout,
                )
            except Exception as exc:
                trace_handle.finish(error=f"{type(exc).__name__}: {exc}")
                raise

            result["metrics"] = _stamp_trace(result["metrics"], trace_handle)
            _finalize_trace(trace_handle, result)
            return result

    async def astream(
        self,
        question: str,
        *,
        profile_name: str | None = None,
        profile: DomainProfile | None = None,
        budget: ExecutionBudget | None = None,
        request_id: str | None = None,
        config: RunnableConfig | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream LangGraph v2 events (`updates` and `custom`) inside an optional Langfuse trace."""
        payload = self._prepare_input(
            question,
            profile_name=profile_name,
            profile=profile,
            budget=budget,
            request_id=request_id,
        )
        with self._observability.start_research_trace(
            question=payload["question"],
            request_id=payload["request_id"],
            profile_name=payload["profile"].name,
            budget=payload["budget"],
        ) as trace_handle:
            run_config = _merge_callbacks(config, trace_handle.callbacks)
            final_snapshot: dict[str, Any] = {}
            try:
                async for part in self._graph.astream(
                    payload,
                    config=run_config,
                    stream_mode=["updates", "custom"],
                    version="v2",
                ):
                    if part.get("type") == "updates" and isinstance(part.get("data"), dict):
                        for node_update in part["data"].values():
                            if isinstance(node_update, dict):
                                if isinstance(node_update.get("metrics"), ExecutionMetrics):
                                    node_update["metrics"] = _stamp_trace(
                                        node_update["metrics"], trace_handle
                                    )
                                final_snapshot.update(node_update)
                    yield part
            except Exception as exc:
                trace_handle.finish(error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                if final_snapshot:
                    _finalize_trace(trace_handle, final_snapshot)
