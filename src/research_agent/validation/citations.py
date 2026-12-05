"""Deterministic citation validation binding controlled S-IDs to verified retrieved URLs."""

from __future__ import annotations

import re

from research_agent.models import (
    CitationRecord,
    CitationValidationReport,
    CitedFinding,
    EvidenceItem,
    FinalResearchResponse,
    StructuredAnswer,
    ValidatedFinding,
)
from research_agent.retrieval.quality import looks_degraded
from research_agent.validation.quotes import verify_finding_quotes

# Matches single or comma-separated source markers like [S1] or [S1, S2, S4]
CITATION_GROUP_RE = re.compile(r"\[(\s*S\d+(?:\s*,\s*S\d+)*\s*)\]", re.IGNORECASE)
SINGLE_SOURCE_ID_RE = re.compile(r"S\d+", re.IGNORECASE)
# Ranges like "S4-S7" or "S4–7"; matched before bare IDs, whose lookarounds reject hyphens.
SOURCE_ID_RANGE_RE = re.compile(r"(?<![\w/.=-])S(\d+)\s*[-–—]\s*S?(\d+)(?![\w-])")
# Unbracketed IDs like "sites (S2, S5)"; the lookarounds skip URLs and trial codes such as S1800E.
BARE_SOURCE_ID_RE = re.compile(r"(?<![\w/.=-])S\d+(?![\w-])")
RAW_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
MAX_RANGE_SPAN = 20
DOWNGRADE_NOTE = (
    "Graded EMERGING instead of ESTABLISHED: no cited source is a trusted primary "
    "publication, registry or regulatory domain."
)
CAUTION_NOTE = (
    "Relies only on source(s) flagged as unreliable (blocked, truncated, or title/content "
    "mismatch); verify against the primary publication."
)


class _CitationRenderer:
    """Validates source IDs, assigns display numbers and renders inline citation links."""

    def __init__(self, ranked_evidence: list[EvidenceItem]) -> None:
        """Index curated evidence by uppercase source ID for citation lookup."""
        self.registry: dict[str, EvidenceItem] = {
            item.source_id.upper(): item for item in ranked_evidence if item.source_id
        }
        self._allowed_urls: set[str] = {item.canonical_url for item in ranked_evidence} | {
            item.original_url for item in ranked_evidence
        }
        self.assigned_numbers: dict[str, int] = {}
        self.citations: list[CitationRecord] = []
        self.invalid_ids: list[str] = []
        self.total_refs = 0
        self.valid_refs = 0

    def register(self, raw_id: str) -> int | None:
        """Validate a source ID and return its display number, adding it to the references."""
        norm = self._lookup(raw_id)
        return self._number_for(norm) if norm else None

    def render(self, text: str, *, allow_new_references: bool) -> str:
        """Strip unverified URLs and convert bracketed, ranged and bare IDs to citation links.

        Args:
            text: Model-generated text containing `S#` markers.
            allow_new_references: When False, sources not already referenced are named by
                domain instead of being added to the reference list (e.g. sources mentioned
                in limitations only to be dismissed).
        """
        rendered = RAW_URL_RE.sub(self._replace_url, text)
        rendered = CITATION_GROUP_RE.sub(
            lambda m: self._cite_many(
                SINGLE_SOURCE_ID_RE.findall(m.group(1)), allow_new_references, sep=" "
            ),
            rendered,
        )
        rendered = SOURCE_ID_RANGE_RE.sub(
            lambda m: self._replace_range(m, allow_new_references), rendered
        )
        rendered = BARE_SOURCE_ID_RE.sub(
            lambda m: (
                self._cite_many([m.group(0)], allow_new_references, sep=" ")
                if m.group(0).upper() in self.registry
                else m.group(0)
            ),
            rendered,
        )
        rendered = re.sub(r"[ \t]{2,}", " ", rendered)
        rendered = re.sub(r" +([.,;:])", r"\1", rendered)
        return rendered.strip()

    def link(self, num: int) -> str:
        """Render a display number as a clickable markdown link."""
        return f"[[{num}]]({self.citations[num - 1].url})"

    def _lookup(self, raw_id: str) -> str | None:
        """Count a reference and return its normalized ID if it exists in the evidence."""
        norm = raw_id.strip().strip("[]").upper()
        if not norm:
            return None
        self.total_refs += 1
        if norm not in self.registry:
            if norm not in self.invalid_ids:
                self.invalid_ids.append(norm)
            return None
        self.valid_refs += 1
        return norm

    def _number_for(self, norm: str) -> int:
        """Return the display number for a valid ID, creating its reference record if needed."""
        if norm in self.assigned_numbers:
            return self.assigned_numbers[norm]
        item = self.registry[norm]
        num = len(self.citations) + 1
        self.assigned_numbers[norm] = num
        self.citations.append(
            CitationRecord(
                number=num,
                source_id=norm,
                work_key=item.work_key,
                title=item.title,
                url=item.original_url or item.canonical_url,
                alternate_urls=list(item.alternate_urls),
                domain=item.domain,
                published_date=item.published_date,
                authority_weight=item.authority_weight,
                is_trusted_domain=item.is_trusted_domain,
                excerpt=item.primary_excerpt(max_chars=360),
            )
        )
        return num

    def _cite_many(self, raw_ids: list[str], allow_new: bool, *, sep: str) -> str:
        """Render several IDs as links (or domain names), dropping invalid ones and duplicates."""
        parts: list[str] = []
        for raw_id in raw_ids:
            norm = self._lookup(raw_id)
            if norm is None:
                continue
            if allow_new or norm in self.assigned_numbers:
                part = self.link(self._number_for(norm))
            else:
                part = self.registry[norm].domain
            if part not in parts:
                parts.append(part)
        return sep.join(parts)

    def _replace_range(self, match: re.Match[str], allow_new: bool) -> str:
        """Expand an `S4-S7` range into the known sources it covers."""
        start, end = int(match.group(1)), int(match.group(2))
        if not 0 < end - start <= MAX_RANGE_SPAN:
            return match.group(0)
        ids = [f"S{i}" for i in range(start, end + 1) if f"S{i}" in self.registry]
        return self._cite_many(ids, allow_new, sep=", ") if ids else match.group(0)

    def _replace_url(self, match: re.Match[str]) -> str:
        """Keep retrieved URLs and strip hallucinated ones."""
        url = match.group(0).rstrip(".,;:")
        return match.group(0) if url in self._allowed_urls else "[unverified-url-removed]"


def _flag_unreliable_sources(
    draft: StructuredAnswer, registry: dict[str, EvidenceItem]
) -> set[str]:
    """Combine model-reported unreliable sources with deterministically detected bot walls."""
    reported = {sid.strip().strip("[]").upper() for sid in draft.unreliable_source_ids}
    detected = {sid for sid, item in registry.items() if looks_degraded(item)}
    return (reported & set(registry)) | detected


def _validate_finding(
    finding: CitedFinding,
    renderer: _CitationRenderer,
    flagged: set[str],
    *,
    require_trusted_for_established: bool,
) -> ValidatedFinding:
    """Validate citations, quote grounding, and evidence strength for one finding."""
    claim_text = renderer.render(finding.claim, allow_new_references=True)
    nums: list[int] = []
    raw_sids = list(finding.source_ids) + [
        s.source_id for s in finding.supporting_quotes if s.source_id not in finding.source_ids
    ]
    for sid in raw_sids:
        num = renderer.register(sid)
        if num is not None and num not in nums:
            nums.append(num)
    # Inline markers inside the claim text may reference sources not listed in source_ids.
    for match in re.finditer(r"\[\[(\d+)\]\]\(", claim_text):
        num = int(match.group(1))
        if 1 <= num <= len(renderer.citations) and num not in nums:
            nums.append(num)

    cited = [renderer.citations[n - 1] for n in nums]
    grounding_status, grounding_note, verified_quotes = verify_finding_quotes(
        finding, renderer.registry, renderer.assigned_numbers
    )
    if grounding_status in ("supported", "partially_supported") and (
        cited and all(c.source_id in flagged for c in cited)
    ):
        grounding_status, grounding_note = "caution", CAUTION_NOTE

    strength = finding.evidence_strength
    strength_note: str | None = None
    if (
        require_trusted_for_established
        and strength == "established"
        and not any(c.is_trusted_domain for c in cited)
    ):
        strength, strength_note = "emerging", DOWNGRADE_NOTE

    return ValidatedFinding(
        claim=claim_text,
        evidence_strength=strength,
        strength_note=strength_note,
        citation_numbers=nums,
        citation_links_markdown=" ".join(renderer.link(n) for n in nums),
        has_valid_citation=bool(nums),
        grounding_status=grounding_status,
        grounding_note=grounding_note,
        verified_quotes=verified_quotes,
    )


def _build_validation_report(
    renderer: _CitationRenderer,
    findings: list[ValidatedFinding],
    flagged: set[str],
    *,
    insufficient_evidence: bool,
) -> CitationValidationReport:
    """Compute aggregate citation validity, coverage, support, and authority metrics."""
    citations = renderer.citations
    total_refs, valid_refs = renderer.total_refs, renderer.valid_refs
    supported = sum(f.grounding_status in ("supported", "partially_supported") for f in findings)
    caution = sum(f.grounding_status == "caution" for f in findings)
    unsupported = len(findings) - supported - caution
    uncited = sum(not f.has_valid_citation for f in findings)

    if insufficient_evidence:
        coverage_rate = claim_support_rate = 1.0
    elif findings:
        coverage_rate = round((len(findings) - uncited) / len(findings), 4)
        claim_support_rate = round(supported / len(findings), 4)
    else:
        coverage_rate = claim_support_rate = 0.0

    trusted_cited = sum(c.is_trusted_domain for c in citations)
    return CitationValidationReport(
        total_references_checked=total_refs,
        valid_references=valid_refs,
        invalid_source_ids=renderer.invalid_ids,
        uncited_findings_count=uncited,
        supported_findings_count=supported,
        unsupported_findings_count=unsupported,
        caution_findings_count=caution,
        flagged_source_ids=sorted(flagged, key=lambda sid: int(sid[1:])),
        citation_validity_rate=round(valid_refs / total_refs, 4) if total_refs > 0 else 1.0,
        citation_coverage_rate=coverage_rate,
        claim_support_rate=claim_support_rate,
        authoritative_source_ratio=round(trusted_cited / len(citations), 4) if citations else 0.0,
    )


def validate_and_render_citations(
    draft: StructuredAnswer,
    ranked_evidence: list[EvidenceItem],
    *,
    require_trusted_for_established: bool = True,
) -> FinalResearchResponse:
    """Deterministically verify all S-ID citations, strip hallucinated IDs/URLs, and bind links.

    References are created only by the executive summary and findings; limitations can link
    to those references but never add new ones.
    """
    renderer = _CitationRenderer(ranked_evidence)
    flagged = _flag_unreliable_sources(draft, renderer.registry)
    rendered_summary = renderer.render(draft.executive_summary, allow_new_references=True)
    validated_findings = [
        _validate_finding(
            finding,
            renderer,
            flagged,
            require_trusted_for_established=require_trusted_for_established,
        )
        for finding in draft.findings
    ]
    rendered_limitations = [
        renderer.render(lim, allow_new_references=False)
        for lim in draft.conflicts_and_limitations
        if lim.strip()
    ]
    report = _build_validation_report(
        renderer,
        validated_findings,
        flagged,
        insufficient_evidence=draft.insufficient_evidence,
    )
    return FinalResearchResponse(
        executive_summary_markdown=rendered_summary,
        findings=validated_findings,
        conflicts_and_limitations=rendered_limitations,
        citations=renderer.citations,
        insufficient_evidence=draft.insufficient_evidence,
        abstention_reason=draft.abstention_reason,
        validation_report=report,
    )
