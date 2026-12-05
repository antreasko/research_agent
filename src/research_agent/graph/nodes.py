"""LangGraph workflow nodes and conditional routing functions.

Flow (wired in `graph/builder.py`):

    plan_research -> execute_searches -> curate_evidence
        -> [should_extract] -> extract_sources (optional)
        -> assess_evidence -> [should_refine]
            -> refine_queries -> execute_searches   (gap-filling loop)
            -> synthesize_answer -> validate_citations

Claude is called only by `plan_research`, `assess_evidence` (planner model) and
`synthesize_answer` (synthesis model). Every other node and both routing functions
are deterministic Python bounded by the run's `ExecutionBudget`.
"""

import time
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from research_agent.graph.prompts import (
    ASSESS_STAGE_INSTRUCTIONS,
    PLAN_STAGE_INSTRUCTIONS,
    SYNTHESIZE_STAGE_INSTRUCTIONS,
)
from research_agent.graph.state import ResearchState
from research_agent.models import (
    EvidenceAssessment,
    EvidenceItem,
    ExecutionMetrics,
    PlannedQuery,
    ResearchPlan,
    StructuredAnswer,
    TokenUsage,
)
from research_agent.providers.anthropic import LLMProvider
from research_agent.providers.tavily import SearchProvider
from research_agent.retrieval.context import (
    build_static_system_prefix,
    pack_evidence_for_assessment,
    pack_evidence_for_synthesis,
)
from research_agent.retrieval.curation import (
    canonicalize_url,
    merge_and_rank_evidence,
    sanitize_excerpt,
    select_extract_candidates,
)
from research_agent.validation.citations import validate_and_render_citations

logger = structlog.get_logger(__name__)


def _emit_custom(event: str, data: dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
        writer({"event": event, **data})
    except Exception:
        # Outside a streaming runtime (e.g., direct unit test calls)
        return


def _elapsed_seconds(state: ResearchState) -> float:
    started = state.get("started_monotonic")
    return max(0.0, time.perf_counter() - started) if started is not None else 0.0


def _budget_stop_reason(state: ResearchState) -> str | None:
    budget = state["budget"]
    iteration = int(state.get("iteration") or 0)
    metrics = state.get("metrics") or ExecutionMetrics(request_id=state.get("request_id", ""))
    elapsed = _elapsed_seconds(state)

    if iteration >= budget.max_iterations:
        return f"Completed {iteration}/{budget.max_iterations} search rounds — writing answer."
    if metrics.tavily_credits >= budget.max_tavily_credits:
        return (
            f"Tavily credit budget used ({metrics.tavily_credits}/{budget.max_tavily_credits}) "
            "— writing answer with current evidence."
        )
    if elapsed >= 0.75 * budget.timeout_seconds:
        return (
            f"Time budget reached ({elapsed:.1f}s / {budget.timeout_seconds:.0f}s) "
            "— writing answer with current evidence."
        )
    return None


def _finish_node(
    state: ResearchState,
    *,
    node_name: str,
    started_at: float,
    event: str,
    event_data: dict[str, Any],
    metrics: ExecutionMetrics | None = None,
    model_id: str | None = None,
    usage: TokenUsage | None = None,
    extra_warnings: list[str] | None = None,
    finalize_total_latency: bool = False,
) -> dict[str, Any]:
    """Record node latency/tokens, emit a custom progress event, and merge warnings."""
    base_metrics = (
        metrics or state.get("metrics") or ExecutionMetrics(request_id=state.get("request_id", ""))
    )
    updated = base_metrics.model_copy(deep=True)
    latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
    updated.node_latencies_ms[node_name] = round(
        updated.node_latencies_ms.get(node_name, 0.0) + latency_ms, 1
    )
    if model_id and usage:
        updated.token_usage = updated.token_usage.add(usage)
        prev = updated.model_token_usage.get(model_id, TokenUsage())
        updated.model_token_usage[model_id] = prev.add(usage)
    if finalize_total_latency:
        updated.total_latency_ms = round(_elapsed_seconds(state) * 1000, 1)

    _emit_custom(event, event_data)
    update: dict[str, Any] = {"metrics": updated}
    if extra_warnings is not None:
        update["warnings"] = [*list(state.get("warnings") or []), *extra_warnings]
    return update


class ResearchNodes:
    """LangGraph node handlers wired to an LLM provider and search provider."""

    def __init__(self, *, llm: LLMProvider, search: SearchProvider) -> None:
        self._llm = llm
        self._search = search

    async def plan_research(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Turn the question into a research plan of targeted Tavily queries (planner model).

        For each query Claude chooses search depth, recency filter and domain mode. Also
        initializes per-run state (iteration counter, evidence pool, metrics).
        """
        t0 = time.perf_counter()
        profile, budget = state["profile"], state["budget"]
        request_id = state.get("request_id") or str(uuid.uuid4())
        started_monotonic = state.get("started_monotonic") or t0
        metrics = state.get("metrics") or ExecutionMetrics(request_id=request_id)

        stage_instructions = PLAN_STAGE_INSTRUCTIONS.format(
            max_queries=budget.max_queries_per_iter,
            domain_mode=profile.default_domain_mode,
        )
        user_content = (
            f"Today's date (UTC): {datetime.now(UTC).strftime('%Y-%m-%d')}\n"
            f"Trusted domains configured: {', '.join(profile.trusted_domains) or 'none'}\n"
            f"Research question:\n{state['question']}"
        )
        llm_res = await self._llm.invoke_structured(
            ResearchPlan,
            system_prefix=build_static_system_prefix(
                profile, stage_instructions=stage_instructions
            ),
            user_content=user_content,
            tier="planner",
            config=config,
        )
        queries = llm_res.parsed.queries[: budget.max_queries_per_iter]
        plan = llm_res.parsed.model_copy(update={"queries": queries})
        plan_summary = f"Objective: {plan.objective}\nQueries ({len(queries)}): " + " | ".join(
            q.query for q in queries
        )
        logger.info("plan_research_complete", request_id=request_id, query_count=len(queries))

        return {
            "request_id": request_id,
            "started_monotonic": started_monotonic,
            "iteration": 0,
            "research_plan": plan,
            "plan_summary": plan_summary,
            "pending_queries": queries,
            "executed_queries": [],
            "raw_hits": [],
            "evidence_pool": {},
            "ranked_evidence": [],
            "extracted_urls": set(),
            **_finish_node(
                state,
                node_name="plan_research",
                started_at=t0,
                event="plan_ready",
                event_data={"objective": plan.objective, "queries": [q.query for q in queries]},
                metrics=metrics,
                model_id=llm_res.model_id,
                usage=llm_res.usage,
                extra_warnings=[],
            ),
        }

    async def execute_searches(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Run the pending queries on Tavily Search in parallel within the remaining credits.

        Increments the iteration counter, so each pass through this node is one search round.
        """
        del config
        t0 = time.perf_counter()
        profile, budget = state["profile"], state["budget"]
        pending = state.get("pending_queries") or []
        iteration = int(state.get("iteration") or 0) + 1
        metrics = (
            state.get("metrics") or ExecutionMetrics(request_id=state.get("request_id", ""))
        ).model_copy(deep=True)
        remaining_credits = max(0, budget.max_tavily_credits - metrics.tavily_credits)

        _emit_custom(
            "search_started", {"iteration": iteration, "queries": [q.query for q in pending]}
        )
        batch = await self._search.search_many(
            pending[: budget.max_queries_per_iter],
            profile=profile,
            max_results=budget.max_results_per_query,
            remaining_credit_budget=remaining_credits,
            session_id=state.get("request_id"),
        )
        metrics.iterations = iteration
        metrics.search_calls += len(batch.executed_queries)
        metrics.cache_hits += batch.cache_hits
        metrics.tavily_credits += batch.credits_used

        return {
            "iteration": iteration,
            "pending_queries": [],
            "raw_hits": batch.hits,
            "executed_queries": [
                *list(state.get("executed_queries") or []),
                *batch.executed_queries,
            ],
            **_finish_node(
                state,
                node_name="execute_searches",
                started_at=t0,
                event="search_complete",
                event_data={
                    "iteration": iteration,
                    "hits": len(batch.hits),
                    "credits_used": batch.credits_used,
                    "cache_hits": batch.cache_hits,
                },
                metrics=metrics,
                extra_warnings=batch.warnings,
            ),
        }

    async def curate_evidence(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Merge new hits into the evidence pool, re-rank everything and assign IDs `S1..Sn`.

        Deterministic: deduplicates URLs and scholarly works, scores by Tavily relevance,
        domain authority and recency, and drops off-topic sources (see `retrieval/curation.py`).
        """
        del config
        t0 = time.perf_counter()
        pool, ranked = merge_and_rank_evidence(
            state.get("evidence_pool") or {},
            state.get("raw_hits") or [],
            profile=state["profile"],
            budget=state["budget"],
        )
        return {
            "raw_hits": [],
            "evidence_pool": pool,
            "ranked_evidence": ranked,
            **_finish_node(
                state,
                node_name="curate_evidence",
                started_at=t0,
                event="evidence_curated",
                event_data={
                    "total_unique_sources": len(pool),
                    "ranked_count": len(ranked),
                    "trusted_count": sum(item.is_trusted_domain for item in ranked),
                },
            ),
        }

    async def extract_sources(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Fetch question-relevant chunks with Tavily Extract for top sources with thin snippets.

        Attaches the chunks to the matching sources without changing their rank or ID, and
        records attempted URLs so a page is never extracted twice.
        """
        del config
        t0 = time.perf_counter()
        profile, budget = state["profile"], state["budget"]
        ranked = list(state.get("ranked_evidence") or [])
        pool = {
            u: item.model_copy(deep=True) for u, item in (state.get("evidence_pool") or {}).items()
        }
        extracted_urls = set(state.get("extracted_urls") or set())
        metrics = (
            state.get("metrics") or ExecutionMetrics(request_id=state.get("request_id", ""))
        ).model_copy(deep=True)

        candidates = select_extract_candidates(
            ranked,
            extracted_urls=extracted_urls,
            profile=profile,
            max_urls=budget.max_extract_urls,
        )
        if not candidates:
            return {}

        _emit_custom("extract_started", {"urls": candidates})
        batch = await self._search.extract_urls(
            candidates,
            query=state["question"],
            chunks_per_source=3,
            extract_depth="basic",
            remaining_credit_budget=max(0, budget.max_tavily_credits - metrics.tavily_credits),
            session_id=state.get("request_id"),
        )
        for url in candidates:
            extracted_urls.update((url, canonicalize_url(url)))

        canon_excerpts = {
            canonicalize_url(url): clean
            for url, chunks in batch.extracted_by_url.items()
            if (clean := [sanitize_excerpt(c) for c in chunks if c.strip()])
        }
        updated_ranked: list[EvidenceItem] = []
        for item in ranked:
            excerpts = canon_excerpts.get(item.canonical_url)
            if excerpts:
                merged = item.model_copy(
                    update={"extracted_excerpts": [*item.extracted_excerpts, *excerpts]}
                )
                updated_ranked.append(merged)
                pool[merged.canonical_url] = merged
            else:
                updated_ranked.append(item)

        executed = list(state.get("executed_queries") or [])
        if batch.executed_query:
            metrics.extract_calls += 1
            executed.append(batch.executed_query)
        metrics.cache_hits += batch.cache_hits
        metrics.tavily_credits += batch.credits_used

        return {
            "evidence_pool": pool,
            "ranked_evidence": updated_ranked,
            "extracted_urls": extracted_urls,
            "executed_queries": executed,
            **_finish_node(
                state,
                node_name="extract_sources",
                started_at=t0,
                event="extract_complete",
                event_data={
                    "extracted_count": len(batch.extracted_by_url),
                    "credits_used": batch.credits_used,
                },
                metrics=metrics,
                extra_warnings=batch.warnings,
            ),
        }

    async def assess_evidence(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Judge whether the evidence answers the question and propose gap-filling queries.

        Uses the planner model to return `is_sufficient`, a coverage score, gaps and up to two
        follow-up queries. Skips the LLM call and reports "sufficient" when no further search
        round is possible (iteration, credit, or time budget reached).
        """
        t0 = time.perf_counter()
        ranked = state.get("ranked_evidence") or []

        stop_reason = _budget_stop_reason(state)
        if stop_reason is not None:
            assessment = EvidenceAssessment(
                is_sufficient=True,
                coverage_score=0.8 if ranked else 0.0,
                rationale=stop_reason,
            )
            _emit_custom(
                "assessment_complete",
                {
                    "is_sufficient": True,
                    "skipped_llm_due_to_budget": True,
                    "stop_reason": stop_reason,
                },
            )
            return {"assessment": assessment}

        executed_list = [
            q.query for q in (state.get("executed_queries") or []) if q.operation == "search"
        ]
        plan = state.get("research_plan")
        sub_qs = (
            "\n".join(f"- {sq}" for sq in (plan.sub_questions if plan else []))
            or "- Answer the question directly."
        )
        user_content = (
            f"Research question:\n{state['question']}\n\n"
            f"Sub-questions:\n{sub_qs}\n\n"
            "Already executed queries:\n" + "\n".join(f"- {q}" for q in executed_list) + "\n\n"
            f"Curated evidence digest ({len(ranked)} sources):\n"
            f"{pack_evidence_for_assessment(ranked)}"
        )
        llm_res = await self._llm.invoke_structured(
            EvidenceAssessment,
            system_prefix=build_static_system_prefix(
                state["profile"], stage_instructions=ASSESS_STAGE_INSTRUCTIONS
            ),
            user_content=user_content,
            tier="planner",
            config=config,
        )
        assessment = llm_res.parsed
        return {
            "assessment": assessment,
            **_finish_node(
                state,
                node_name="assess_evidence",
                started_at=t0,
                event="assessment_complete",
                event_data={
                    "is_sufficient": assessment.is_sufficient,
                    "coverage_score": assessment.coverage_score,
                    "gaps": assessment.gaps,
                },
                model_id=llm_res.model_id,
                usage=llm_res.usage,
            ),
        }

    async def refine_queries(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Queue the assessment's follow-up queries for the next search round (no LLM call).

        Drops queries that were already executed and keeps at most two.
        """
        del config
        assessment = state.get("assessment")
        budget = state["budget"]
        already_ran = {
            q.query.strip().lower()
            for q in (state.get("executed_queries") or [])
            if q.operation == "search"
        }

        follow_ups: list[PlannedQuery] = []
        if assessment:
            for q in assessment.follow_up_queries:
                if q.query.strip().lower() not in already_ran:
                    follow_ups.append(q)
                if len(follow_ups) >= min(2, budget.max_queries_per_iter):
                    break

        _emit_custom("refining_search", {"follow_up_queries": [q.query for q in follow_ups]})
        return {"pending_queries": follow_ups}

    async def synthesize_answer(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Write the cited, evidence-graded answer from the curated sources (synthesis model).

        The model may cite only `S1..Sn` IDs and must abstain when evidence is insufficient.
        Returns an abstention without calling the LLM when no sources survived curation.
        """
        t0 = time.perf_counter()
        ranked = state.get("ranked_evidence") or []

        if not ranked:
            draft = StructuredAnswer(
                executive_summary=(
                    "No relevant authoritative sources were retrieved for this query, so an "
                    "evidence-grounded answer cannot be provided."
                ),
                findings=[],
                conflicts_and_limitations=[
                    "Zero search results passed relevance filtering or external retrieval failed."
                ],
                insufficient_evidence=True,
                abstention_reason="No supporting evidence was retrieved from web search.",
            )
            _emit_custom("synthesis_complete", {"insufficient_evidence": True, "findings": 0})
            return {"draft_answer": draft}

        packed = pack_evidence_for_synthesis(ranked, max_chars=state["budget"].max_context_chars)
        user_content = (
            f"Research question:\n{state['question']}\n\n"
            f"Curated evidence ({len(ranked)} sources):\n{packed}"
        )
        llm_res = await self._llm.invoke_structured(
            StructuredAnswer,
            system_prefix=build_static_system_prefix(
                state["profile"], stage_instructions=SYNTHESIZE_STAGE_INSTRUCTIONS
            ),
            user_content=user_content,
            tier="synthesis",
            config=config,
        )
        return {
            "draft_answer": llm_res.parsed,
            **_finish_node(
                state,
                node_name="synthesize_answer",
                started_at=t0,
                event="synthesis_complete",
                event_data={
                    "insufficient_evidence": llm_res.parsed.insufficient_evidence,
                    "findings": len(llm_res.parsed.findings),
                },
                model_id=llm_res.model_id,
                usage=llm_res.usage,
            ),
        }

    async def validate_citations(
        self,
        state: ResearchState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Check every citation against the retrieved sources and render numbered references.

        Deterministic: removes source IDs the model invented, verifies supporting quotes,
        flags uncited/unsupported findings and records final run metrics.
        """
        del config
        t0 = time.perf_counter()
        ranked = state.get("ranked_evidence") or []
        draft = state.get("draft_answer") or StructuredAnswer(
            executive_summary="No response was generated.",
            findings=[],
            insufficient_evidence=True,
            abstention_reason="Synthesis did not produce a structured answer.",
        )

        final_response = validate_and_render_citations(
            draft,
            ranked,
            require_trusted_for_established=bool(state["profile"].trusted_domains),
        )
        report = final_response.validation_report
        new_warnings: list[str] = []
        if report.invalid_source_ids:
            new_warnings.append(
                "Removed unverified citation ID(s) generated by model: "
                + ", ".join(report.invalid_source_ids)
            )
        if not final_response.insufficient_evidence and report.uncited_findings_count > 0:
            new_warnings.append(
                f"{report.uncited_findings_count} finding(s) lacked a verified source citation."
            )
        if not final_response.insufficient_evidence and report.unsupported_findings_count > 0:
            new_warnings.append(
                f"{report.unsupported_findings_count} finding(s) had supporting quotes that "
                f"did not match the cited source text (claim support rate: "
                f"{report.claim_support_rate:.0%})."
            )

        return {
            "response": final_response,
            "evidence": ranked,
            **_finish_node(
                state,
                node_name="validate_citations",
                started_at=t0,
                event="validation_complete",
                event_data={
                    "citations_count": len(final_response.citations),
                    "validity_rate": report.citation_validity_rate,
                    "coverage_rate": report.citation_coverage_rate,
                    "claim_support_rate": report.claim_support_rate,
                },
                extra_warnings=new_warnings,
                finalize_total_latency=True,
            ),
        }


def should_extract(state: ResearchState) -> Literal["extract_sources", "assess_evidence"]:
    """Route to Tavily Extract only when a top source has thin snippets and budget allows.

    Requires `max_extract_urls > 0`, credits left, under 65% of the time budget, and at least
    one candidate from `select_extract_candidates`.
    """
    budget = state["budget"]
    metrics = state.get("metrics") or ExecutionMetrics()
    if budget.max_extract_urls <= 0 or metrics.tavily_credits >= budget.max_tavily_credits:
        return "assess_evidence"
    if _elapsed_seconds(state) >= 0.65 * budget.timeout_seconds:
        return "assess_evidence"

    candidates = select_extract_candidates(
        state.get("ranked_evidence") or [],
        extracted_urls=set(state.get("extracted_urls") or set()),
        profile=state["profile"],
        max_urls=budget.max_extract_urls,
    )
    return "extract_sources" if candidates else "assess_evidence"


def should_refine(state: ResearchState) -> Literal["refine_queries", "synthesize_answer"]:
    """Loop back for gap-filling searches only when evidence is insufficient and budgets permit.

    Refines only if the assessment is not sufficient, it proposed at least one query not
    already executed, fewer than `max_iterations` rounds have run, and credits and 75% of
    the time budget remain. Otherwise proceeds to synthesis.
    """
    assessment = state.get("assessment")
    if assessment is None or assessment.is_sufficient or not assessment.follow_up_queries:
        return "synthesize_answer"
    if _budget_stop_reason(state) is not None:
        return "synthesize_answer"

    already_ran = {
        q.query.strip().lower()
        for q in (state.get("executed_queries") or [])
        if q.operation == "search"
    }
    has_novel = any(
        q.query.strip().lower() not in already_ran for q in assessment.follow_up_queries
    )
    return "refine_queries" if has_novel else "synthesize_answer"
