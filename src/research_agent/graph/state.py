"""Typed LangGraph input, internal, and output state schemas."""

from __future__ import annotations

from typing import NotRequired, TypedDict

from research_agent.config import DomainProfile, ExecutionBudget
from research_agent.models import (
    EvidenceAssessment,
    EvidenceItem,
    ExecutedQuery,
    ExecutionMetrics,
    FinalResearchResponse,
    PlannedQuery,
    RawSearchHit,
    ResearchPlan,
    StructuredAnswer,
)


class ResearchInput(TypedDict):
    """Public input schema validated at graph entry."""

    question: str
    profile: DomainProfile
    budget: ExecutionBudget
    request_id: NotRequired[str]
    started_monotonic: NotRequired[float]


class ResearchState(TypedDict):
    """Internal working state shared across LangGraph nodes."""

    # Inputs / immutable run config
    question: str
    profile: DomainProfile
    budget: ExecutionBudget
    request_id: NotRequired[str]
    started_monotonic: NotRequired[float]

    # Iterative retrieval & curation channels
    iteration: NotRequired[int]
    research_plan: NotRequired[ResearchPlan | None]
    plan_summary: NotRequired[str]
    pending_queries: NotRequired[list[PlannedQuery]]
    executed_queries: NotRequired[list[ExecutedQuery]]
    raw_hits: NotRequired[list[RawSearchHit]]
    evidence_pool: NotRequired[dict[str, EvidenceItem]]
    ranked_evidence: NotRequired[list[EvidenceItem]]
    extracted_urls: NotRequired[set[str]]
    assessment: NotRequired[EvidenceAssessment | None]

    # Synthesis & validation channels
    draft_answer: NotRequired[StructuredAnswer | None]
    response: NotRequired[FinalResearchResponse | None]
    evidence: NotRequired[list[EvidenceItem]]

    # Telemetry & warnings
    metrics: NotRequired[ExecutionMetrics]
    warnings: NotRequired[list[str]]


class ResearchOutput(TypedDict):
    """Filtered public output schema returned by `graph.ainvoke()`."""

    plan_summary: str
    research_plan: ResearchPlan | None
    response: FinalResearchResponse | None
    evidence: list[EvidenceItem]
    executed_queries: list[ExecutedQuery]
    metrics: ExecutionMetrics
    warnings: list[str]
