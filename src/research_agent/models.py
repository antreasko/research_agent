"""Typed Pydantic schemas for planning, retrieval, synthesis, citations, and metrics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SearchDepth = Literal["basic", "advanced", "fast", "ultra-fast"]
TimeRange = Literal["day", "week", "month", "year"]
DomainMode = Literal["prefer", "restrict", "open"]
EvidenceStrength = Literal["established", "emerging", "preliminary", "conflicting"]
GroundingStatus = Literal["unchecked", "supported", "partially_supported", "unsupported", "caution"]


class PlannedQuery(BaseModel):
    """Single Tavily search query designed by the planner or refiner."""

    query: str = Field(
        ..., min_length=3, max_length=400, description="Focused search query string."
    )
    rationale: str = Field(default="", description="Why this sub-query is needed.")
    search_depth: SearchDepth = Field(
        default="fast",
        description="Use 'fast' (1 credit) by default for low latency; escalate to 'basic' or 'advanced' only when needed.",
    )
    time_range: TimeRange | None = Field(
        default=None,
        description="Relative publish-date filter when recency is needed (e.g. 'year', 'month').",
    )
    start_date: str | None = Field(
        default=None,
        description="Optional ISO start date YYYY-MM-DD when a specific lower bound is needed.",
    )
    domain_mode: DomainMode = Field(
        default="prefer",
        description="'prefer' boosts trusted domains without empty-result risk; 'restrict' hard-filters; 'open' disables domain targeting.",
    )


class ResearchPlan(BaseModel):
    """Structured research plan produced by `plan_research`."""

    objective: str = Field(..., description="One-sentence restatement of the user's research goal.")
    sub_questions: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Concrete sub-questions to answer from retrieved evidence.",
    )
    queries: list[PlannedQuery] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Initial orthogonal Tavily search queries (1-3 recommended).",
    )


class RawSearchHit(BaseModel):
    """Normalized raw hit returned by Tavily Search."""

    url: str
    title: str = "Untitled"
    content: str = ""
    score: float = 0.0
    published_date: str | None = None
    query: str = ""


class ExecutedQuery(BaseModel):
    """Audit record for a single Tavily Search or Extract call."""

    operation: Literal["search", "extract"] = "search"
    query: str
    search_depth: str = "basic"
    domain_mode: str = "prefer"
    time_range: str | None = None
    result_count: int = 0
    credits_used: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None


class EvidenceItem(BaseModel):
    """Curated, deduplicated source stored in graph state with a controlled ID."""

    source_id: str = Field(
        default="", description="Controlled registry ID assigned after ranking (e.g. S1)."
    )
    work_key: str = Field(
        default="",
        description="Canonical scholarly work key (DOI/PMID/PMCID/NCT/PII, normalized title, or URL).",
    )
    canonical_url: str
    original_url: str
    alternate_urls: list[str] = Field(default_factory=list)
    domain: str
    title: str = "Untitled"
    snippets: list[str] = Field(default_factory=list)
    extracted_excerpts: list[str] = Field(default_factory=list)
    published_date: str | None = None
    tavily_score: float = 0.0
    authority_weight: float = 0.35
    recency_score: float = 0.5
    composite_score: float = 0.0
    is_trusted_domain: bool = False
    matched_queries: list[str] = Field(default_factory=list)

    def combined_text(self) -> str:
        """Return best available text (extracted excerpts preferred, plus search snippets)."""
        parts: list[str] = []
        seen: set[str] = set()
        for chunk in [*self.extracted_excerpts, *self.snippets]:
            cleaned = " ".join(chunk.split()).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                parts.append(cleaned)
        return "\n".join(parts)

    def primary_excerpt(self, max_chars: int = 400) -> str:
        """Return a truncated preview excerpt of this source's combined text."""
        text = self.combined_text()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."


class EvidenceAssessment(BaseModel):
    """Structured sufficiency & gap-analysis output from `assess_evidence`."""

    is_sufficient: bool = Field(
        ...,
        description="True when retrieved evidence adequately covers the question or clearly shows no clinical evidence exists.",
    )
    coverage_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Estimated proportion of sub-questions answered by current evidence.",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Specific missing facts, trial phases, safety endpoints, or comparative evidence.",
    )
    follow_up_queries: list[PlannedQuery] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "Up to 2 gap-filling queries if is_sufficient is False; each targets one intervention "
            "and one aspect in under 12 words."
        ),
    )
    rationale: str = Field(
        default="",
        description="Concise explanation of sufficiency decision.",
    )


class SourceSupport(BaseModel):
    """Single source citation paired with a verbatim supporting quote from that source."""

    source_id: str = Field(..., description="Controlled source ID (e.g. 'S1').")
    supporting_quote: str = Field(
        default="",
        description="Short verbatim quote (10-30 words) copied directly from that source's text.",
    )


class CitedFinding(BaseModel):
    """Single factual finding generated by the synthesizer bound to controlled S-IDs."""

    claim: str = Field(..., min_length=5, description="Concise, evidence-grounded factual claim.")
    evidence_strength: EvidenceStrength = Field(
        default="emerging",
        description="Evidence maturity classification per domain rubric.",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Controlled source IDs from <evidence_sources> supporting this claim, e.g. ['S1', 'S3'].",
    )
    supporting_quotes: list[SourceSupport] = Field(
        default_factory=list,
        description="Per-source verbatim supporting quotes copied directly from each cited source.",
    )


class StructuredAnswer(BaseModel):
    """Structured output produced by `synthesize_answer` before deterministic validation."""

    executive_summary: str = Field(
        ...,
        description="Concise 1-2 paragraph synthesis with inline controlled markers like [S1] or [S2]. Never output raw URLs.",
    )
    findings: list[CitedFinding] = Field(
        default_factory=list,
        description="Key structured findings, each referencing one or more controlled source IDs.",
    )
    conflicts_and_limitations: list[str] = Field(
        default_factory=list,
        description="Explicit conflicts across studies, methodological limitations, or gaps in retrieved evidence.",
    )
    unreliable_source_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Source IDs whose page is truncated, blocked (e.g. captcha), mixes several works, or "
            "whose title does not match its content."
        ),
    )
    insufficient_evidence: bool = Field(
        default=False,
        description="Set True if the retrieved sources cannot support an answer or refute a false premise.",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Required explanation when insufficient_evidence is True.",
    )


class CitationRecord(BaseModel):
    """Verified, user-facing citation bound to a canonical retrieved URL."""

    number: int = Field(..., ge=1)
    source_id: str
    work_key: str = ""
    title: str
    url: str
    alternate_urls: list[str] = Field(default_factory=list)
    domain: str
    published_date: str | None = None
    authority_weight: float = 0.35
    is_trusted_domain: bool = False
    excerpt: str = ""


class VerifiedQuote(BaseModel):
    """Deterministic quote-in-source verification result for one cited source."""

    source_id: str
    citation_number: int | None = None
    quote: str = ""
    status: GroundingStatus = "unsupported"
    match_score: float = 0.0
    missing_numbers: list[str] = Field(default_factory=list)


class ValidatedFinding(BaseModel):
    """Post-validation finding with sequential citation numbers and grounding status."""

    claim: str
    evidence_strength: EvidenceStrength
    strength_note: str | None = None
    citation_numbers: list[int] = Field(default_factory=list)
    citation_links_markdown: str = ""
    has_valid_citation: bool = False
    grounding_status: GroundingStatus = "unchecked"
    grounding_note: str | None = None
    verified_quotes: list[VerifiedQuote] = Field(default_factory=list)


class CitationValidationReport(BaseModel):
    """Deterministic citation audit metrics produced by `validate_citations`."""

    total_references_checked: int = 0
    valid_references: int = 0
    invalid_source_ids: list[str] = Field(default_factory=list)
    uncited_findings_count: int = 0
    supported_findings_count: int = 0
    unsupported_findings_count: int = 0
    caution_findings_count: int = 0
    flagged_source_ids: list[str] = Field(default_factory=list)
    citation_validity_rate: float = 1.0
    citation_coverage_rate: float = 1.0
    claim_support_rate: float = 1.0
    authoritative_source_ratio: float = 0.0


class FinalResearchResponse(BaseModel):
    """Verified, rendered research answer returned to CLI, UI, and evaluators."""

    executive_summary_markdown: str
    findings: list[ValidatedFinding] = Field(default_factory=list)
    conflicts_and_limitations: list[str] = Field(default_factory=list)
    citations: list[CitationRecord] = Field(default_factory=list)
    insufficient_evidence: bool = False
    abstention_reason: str | None = None
    validation_report: CitationValidationReport = Field(default_factory=CitationValidationReport)


class TokenUsage(BaseModel):
    """Token breakdown across Anthropic calls, including prompt caching metrics."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Return total base, output, and cache tokens."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return a new TokenUsage summing this instance with `other`."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_creation_input_tokens=(
                self.cache_creation_input_tokens + other.cache_creation_input_tokens
            ),
            cache_read_input_tokens=(self.cache_read_input_tokens + other.cache_read_input_tokens),
        )


class ExecutionMetrics(BaseModel):
    """End-to-end execution telemetry for transparency and evaluation."""

    request_id: str = ""
    total_latency_ms: float = 0.0
    node_latencies_ms: dict[str, float] = Field(default_factory=dict)
    iterations: int = 0
    search_calls: int = 0
    extract_calls: int = 0
    cache_hits: int = 0
    tavily_credits: int = 0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_token_usage: dict[str, TokenUsage] = Field(default_factory=dict)
    trace_id: str | None = None
    trace_url: str | None = None
