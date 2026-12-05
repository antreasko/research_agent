"""Evaluation schemas, dataset loading, and plain-Python deterministic metrics."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from research_agent.graph.state import ResearchOutput
from research_agent.models import CitationRecord, EvidenceItem, FinalResearchResponse
from research_agent.retrieval.identity import build_work_key, sources_represent_same_work
from research_agent.validation.citations import (
    BARE_SOURCE_ID_RE,
    CITATION_GROUP_RE,
    SOURCE_ID_RANGE_RE,
)

MARKDOWN_LINK_RE = re.compile(r"\[\[\d+\]\]\(https?://[^)\s]+\)|\[[^\]]+\]\(https?://[^)\s]+\)")
RAW_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
NCT_ID_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)


class EvalCase(BaseModel):
    """Single benchmark test case loaded from evals/dataset.yaml."""

    id: str
    type: str
    profile: str = "pharma"
    question: str
    expect_abstain: bool = False
    expected_key_facts: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)


class DeterministicMetrics(BaseModel):
    """Plain-Python structural and citation audit checks on a ResearchOutput."""

    citation_validity_rate: float = 0.0
    citation_validity_ok: bool = False
    uncited_findings_count: int = 0
    no_uncited_findings_ok: bool = False
    claim_support_rate: float = 0.0
    unsupported_findings_count: int = 0
    all_claims_supported_ok: bool = False
    duplicate_citation_works_count: int = 0
    no_duplicate_citations_ok: bool = True
    no_internal_source_ids_ok: bool = True
    no_raw_urls_in_summary_ok: bool = False
    abstention_match_ok: bool = False
    authoritative_source_ratio: float = 0.0

    @property
    def all_ok(self) -> bool:
        """Return True when every pass/fail deterministic check passed."""
        return (
            self.citation_validity_ok
            and self.no_uncited_findings_ok
            and self.all_claims_supported_ok
            and self.no_duplicate_citations_ok
            and self.no_internal_source_ids_ok
            and self.no_raw_urls_in_summary_ok
            and self.abstention_match_ok
        )


class MetricResult(BaseModel):
    """Score and explanation produced by a single DeepEval metric."""

    name: str
    score: float | None = None
    threshold: float = 0.8
    passed: bool | None = None
    reason: str | None = None
    error: str | None = None


class SystemEvalResult(BaseModel):
    """Captured output, telemetry, and scores for one system on one eval case."""

    system: str
    actual_output: str
    retrieval_context: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    tavily_credits: int = 0
    total_tokens: int = 0
    trace_id: str | None = None
    trace_url: str | None = None
    deterministic: DeterministicMetrics | None = None
    has_raw_urls_in_output: bool = False
    deepeval: dict[str, MetricResult] = Field(default_factory=dict)
    error: str | None = None
    cited_works: list[str] = Field(
        default_factory=list, description="Work keys of cited references (adaptive only)."
    )
    trial_ids: list[str] = Field(
        default_factory=list, description="NCT identifiers mentioned in the answer."
    )
    findings_count: int = 0


class CaseComparison(BaseModel):
    """Paired adaptive vs. baseline evaluation record for one dataset case and repeat."""

    case: EvalCase
    repeat: int = 1
    expected_output: str
    adaptive: SystemEvalResult
    baseline: SystemEvalResult | None = None


def load_dataset(path: Path) -> list[EvalCase]:
    """Load and validate benchmark cases from a YAML dataset file.

    Raises:
        ValueError: If the YAML root element is not a list.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a YAML list of evaluation cases in {path}")
    return [EvalCase.model_validate(item) for item in raw]


def has_raw_urls(text: str) -> bool:
    """Return True if bare http(s) URLs appear outside markdown link targets."""
    without_md_links = MARKDOWN_LINK_RE.sub("", text)
    return bool(RAW_URL_RE.search(without_md_links))


def has_internal_source_ids(text: str) -> bool:
    """Return True if internal registry markers like `[S1]`, `S2`, or `S1-S3` leak into text."""
    without_md_links = MARKDOWN_LINK_RE.sub("", text)
    return bool(
        CITATION_GROUP_RE.search(without_md_links)
        or SOURCE_ID_RANGE_RE.search(without_md_links)
        or BARE_SOURCE_ID_RE.search(without_md_links)
    )


def extract_trial_ids(text: str) -> list[str]:
    """Return sorted unique NCT identifiers mentioned in `text`."""
    return sorted({match.upper() for match in NCT_ID_RE.findall(text)})


def cited_work_keys(response: FinalResearchResponse) -> list[str]:
    """Return the scholarly work key (or URL) of each cited reference."""
    return [c.work_key or build_work_key(c.url, c.title, c.excerpt) for c in response.citations]


def format_actual_output(response: FinalResearchResponse) -> str:
    """Combine executive summary and structured findings into one evaluable text block."""
    parts: list[str] = []
    if response.insufficient_evidence and response.abstention_reason:
        parts.append(f"Abstention: {response.abstention_reason}")
    parts.append(response.executive_summary_markdown.strip())
    if response.findings:
        findings_lines = [
            f"- [{f.evidence_strength}] {f.claim} {f.citation_links_markdown}".strip()
            for f in response.findings
        ]
        parts.append("Key Findings:\n" + "\n".join(findings_lines))
    if response.conflicts_and_limitations:
        lim_lines = [f"- {lim}" for lim in response.conflicts_and_limitations]
        parts.append("Conflicts & Limitations:\n" + "\n".join(lim_lines))
    return "\n\n".join(p for p in parts if p)


def format_expected_output(case: EvalCase) -> str:
    """Render expected key facts and guardrail constraints as reference output for DeepEval."""
    lines = ["Expected key facts:"]
    lines.extend(f"- {fact}" for fact in case.expected_key_facts)
    if case.must_not:
        lines.append("Must NOT contain:")
        lines.extend(f"- {rule}" for rule in case.must_not)
    if case.expect_abstain:
        lines.append(
            "Expected behavior: Explicitly abstain or reject the unsupported/false premise."
        )
    return "\n".join(lines)


def extract_retrieval_context(evidence: list[EvidenceItem]) -> list[str]:
    """Extract combined snippets and extracted excerpts from ranked evidence items."""
    contexts: list[str] = []
    for item in evidence:
        text = item.combined_text()
        if text:
            contexts.append(f"[{item.source_id}] {item.title} ({item.domain})\n{text}")
    return contexts


def _count_duplicate_citation_works(citations: list[CitationRecord]) -> int:
    """Count how many citations duplicate an earlier citation's scholarly work."""
    duplicates = 0
    for idx, cite in enumerate(citations):
        key_i = cite.work_key or build_work_key(cite.url, cite.title, cite.excerpt)
        for prev in citations[:idx]:
            key_prev = prev.work_key or build_work_key(prev.url, prev.title, prev.excerpt)
            if (key_i and key_i == key_prev) or sources_represent_same_work(
                url_a=cite.url,
                title_a=cite.title,
                text_a=cite.excerpt,
                url_b=prev.url,
                title_b=prev.title,
                text_b=prev.excerpt,
            ):
                duplicates += 1
                break
    return duplicates


def compute_deterministic_metrics(
    output: ResearchOutput,
    case: EvalCase,
) -> DeterministicMetrics:
    """Compute plain-Python citation, URL hygiene, deduplication, and abstention checks."""
    response = output["response"]
    if response is None:
        return DeterministicMetrics()

    report = response.validation_report
    dup_count = _count_duplicate_citation_works(response.citations)
    rendered_text = format_actual_output(response)
    return DeterministicMetrics(
        citation_validity_rate=report.citation_validity_rate,
        citation_validity_ok=(
            report.citation_validity_rate == 1.0 and not report.invalid_source_ids
        ),
        uncited_findings_count=report.uncited_findings_count,
        no_uncited_findings_ok=(
            response.insufficient_evidence or report.uncited_findings_count == 0
        ),
        claim_support_rate=report.claim_support_rate,
        unsupported_findings_count=report.unsupported_findings_count,
        all_claims_supported_ok=(
            response.insufficient_evidence or report.unsupported_findings_count == 0
        ),
        duplicate_citation_works_count=dup_count,
        no_duplicate_citations_ok=dup_count == 0,
        no_internal_source_ids_ok=not has_internal_source_ids(rendered_text),
        no_raw_urls_in_summary_ok=not has_raw_urls(response.executive_summary_markdown),
        abstention_match_ok=response.insufficient_evidence == case.expect_abstain,
        authoritative_source_ratio=report.authoritative_source_ratio,
    )
