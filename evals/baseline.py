"""Single-search + single-LLM baseline runner for side-by-side evaluation."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import AsyncTavilyClient

from research_agent.config import ExecutionBudget, Settings
from research_agent.observability.langfuse import ObservabilityManager
from research_agent.providers.anthropic import extract_token_usage

BASELINE_SYSTEM_PROMPT = (
    "You are a concise research assistant. Answer the user's question directly using the "
    "provided web search results and include source URLs when available."
)
BASELINE_MAX_RESULTS = 5


@dataclass
class BaselineOutput:
    """Result returned by the single-shot baseline pipeline."""

    actual_output: str
    retrieval_context: list[str]
    latency_ms: float
    tavily_credits: int
    total_tokens: int
    trace_id: str | None = None
    trace_url: str | None = None


class BaselineRunner:
    """Simple 1-search + 1-LLM baseline without domain policy, Extract, or citation validation."""

    def __init__(
        self,
        settings: Settings,
        *,
        observability: ObservabilityManager | None = None,
    ) -> None:
        """Initialize the baseline Tavily client, Claude model, and optional tracer."""
        self._settings = settings
        anthropic_key, tavily_key = settings.require_api_keys()
        self._observability = observability or ObservabilityManager(settings)
        self._tavily = AsyncTavilyClient(api_key=tavily_key)
        # Omit temperature: Claude 5.x models reject non-default sampling parameters.
        self._llm = ChatAnthropic(
            model=settings.anthropic_synthesis_model,
            max_tokens=4096,
            reasoning_effort="medium",
            timeout=settings.anthropic_timeout_seconds,
            api_key=anthropic_key,
        )

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
                if not isinstance(block, dict) or block.get("type") == "text"
            ]
            return "".join(parts).strip()
        return str(content).strip()

    async def _run_search(self, question: str) -> tuple[list[dict[str, Any]], int]:
        """Execute a single basic Tavily search inside a Langfuse tool span."""
        with self._observability.trace_tool(
            name="tavily.search.baseline",
            input_data={
                "query": question,
                "search_depth": "basic",
                "max_results": BASELINE_MAX_RESULTS,
            },
        ) as span:
            raw = await self._tavily.search(
                query=question,
                search_depth="basic",
                max_results=BASELINE_MAX_RESULTS,
                include_usage=True,
                timeout=self._settings.tavily_timeout_seconds,
            )
            results = raw.get("results", []) if isinstance(raw, dict) else []
            usage = raw.get("usage") if isinstance(raw, dict) else None
            credits = int(usage.get("credits", 1)) if isinstance(usage, dict) else 1
            span.finish(
                output={"result_count": len(results)},
                metadata={"tavily_credits": credits},
                usage_details={"tavily_credits": credits},
            )
        return results, credits

    @staticmethod
    def _format_search_context(results: list[dict[str, Any]]) -> tuple[list[str], str]:
        contexts: list[str] = []
        prompt_blocks: list[str] = []
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title") or "Untitled")
            url = str(item.get("url") or "")
            content = " ".join(str(item.get("content") or "").split())
            if content:
                contexts.append(f"{title} ({url})\n{content}")
                prompt_blocks.append(f"[{idx}] {title}\nURL: {url}\n{content}")
        prompt_text = (
            "\n\n".join(prompt_blocks) if prompt_blocks else "(No search results returned.)"
        )
        return contexts, prompt_text

    async def run(self, question: str, *, profile_name: str = "pharma") -> BaselineOutput:
        """Execute one basic Tavily search followed by one Claude generation call."""
        t0 = time.perf_counter()
        request_id = f"baseline-{uuid.uuid4().hex[:12]}"
        budget = ExecutionBudget(
            max_iterations=2,
            max_queries_per_iter=1,
            max_results_per_query=BASELINE_MAX_RESULTS,
        )

        with self._observability.start_research_trace(
            question=question,
            request_id=request_id,
            profile_name=profile_name,
            budget=budget,
            trace_name="baseline-research-run",
            extra_tags=["eval-baseline"],
        ) as trace_handle:
            results, credits = await self._run_search(question)
            contexts, prompt_context = self._format_search_context(results)
            user_prompt = f"Question: {question}\n\nSearch results:\n{prompt_context}"

            config = {"callbacks": trace_handle.callbacks} if trace_handle.callbacks else None
            msg = await self._llm.ainvoke(
                [SystemMessage(content=BASELINE_SYSTEM_PROMPT), HumanMessage(content=user_prompt)],
                config=config,
            )
            answer_text = self._extract_text(getattr(msg, "content", ""))
            token_usage = extract_token_usage(msg)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)

            trace_handle.finish(
                output={"actual_output": answer_text},
                metadata={"latency_ms": latency_ms, "tavily_credits": credits},
                usage_details={
                    "tavily_credits": credits,
                    "input_tokens": token_usage.input_tokens,
                    "output_tokens": token_usage.output_tokens,
                },
            )
            return BaselineOutput(
                actual_output=answer_text,
                retrieval_context=contexts,
                latency_ms=latency_ms,
                tavily_credits=credits,
                total_tokens=token_usage.total_tokens,
                trace_id=trace_handle.trace_id,
                trace_url=trace_handle.trace_url,
            )
