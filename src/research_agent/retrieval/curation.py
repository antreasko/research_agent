"""Deterministic URL normalization, deduplication, composite scoring, and extract candidate selection."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from research_agent.config import DomainProfile, ExecutionBudget
from research_agent.models import EvidenceItem, RawSearchHit
from research_agent.retrieval.diversity import select_diverse
from research_agent.retrieval.identity import deduplicate_by_work
from research_agent.retrieval.quality import looks_degraded

TRACKING_PARAM_PREFIXES = ("utm_", "mc_")
TRACKING_PARAMS = frozenset(
    {"fbclid", "gclid", "dclid", "msclkid", "ref", "ref_src", "si", "yclid", "_hsenc", "_hsmi"}
)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_url(url: str) -> str:
    """Normalize a URL for reliable cross-query deduplication."""
    raw = url.strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    if scheme == "http":
        scheme = "https"
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host.endswith(":443") and scheme == "https":
        host = host[:-4]
    path = parts.path.rstrip("/") or "/"

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
        and not any(k.lower().startswith(p) for p in TRACKING_PARAM_PREFIXES)
    ]
    kept_params.sort()
    query = urlencode(kept_params, doseq=True)
    return urlunsplit((scheme, host, path, query, ""))


def extract_domain(url: str) -> str:
    """Extract normalized hostname (without leading www.)."""
    host = urlsplit(url.strip()).netloc.lower()
    if ":" in host:
        host = host.split(":", 1)[0]
    return host.removeprefix("www.")


def sanitize_excerpt(text: str) -> str:
    """Remove control chars and collapse whitespace in untrusted web snippets."""
    cleaned = CONTROL_CHARS_RE.sub("", text)
    cleaned = cleaned.replace("</source>", "[/source]").replace("<source", "[source")
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _parse_exact_date(raw: str) -> datetime | None:
    """Parse ISO 8601 or RFC 2822 date strings to UTC datetimes."""
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        pass
    # RFC 2822 is common in Tavily published_date, e.g. "Tue, 11 Mar 2025 17:00:00 GMT".
    try:
        dt = parsedate_to_datetime(raw)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def normalize_published_date(date_str: str | None) -> str | None:
    """Return a `YYYY-MM-DD` date, keeping year-only or unparseable values unchanged."""
    if not date_str or not date_str.strip():
        return None
    raw = date_str.strip()
    dt = _parse_exact_date(raw)
    return dt.date().isoformat() if dt else raw


def _parse_date(date_str: str | None) -> datetime | None:
    """Parse ISO 8601, RFC 2822, or bare-year publication date strings to UTC datetimes."""
    if not date_str:
        return None
    raw = date_str.strip()
    if not raw:
        return None
    dt = _parse_exact_date(raw)
    if dt is not None:
        return dt
    # Try bare year (e.g. "2025")
    match = re.search(r"\b(20\d{2})\b", raw)
    if match:
        return datetime(int(match.group(1)), 6, 15, tzinfo=UTC)
    return None


def compute_recency_score(published_date: str | None, *, now: datetime | None = None) -> float:
    """Map publication recency to [0.35, 1.0]; undated records stay neutral (0.50)."""
    dt = _parse_date(published_date)
    if dt is None:
        return 0.50
    ref = now or datetime.now(UTC)
    age_days = max(0.0, (ref - dt).total_seconds() / 86_400.0)
    if age_days <= 90:
        return 1.00
    if age_days <= 365:
        return 0.85
    if age_days <= 730:
        return 0.65
    if age_days <= 1460:
        return 0.50
    return 0.35


def _score_item(item: EvidenceItem, *, now: datetime | None = None) -> EvidenceItem:
    recency = compute_recency_score(item.published_date, now=now)
    clamped_tavily = max(0.0, min(1.0, item.tavily_score))
    composite = round(
        0.55 * clamped_tavily + 0.25 * item.authority_weight + 0.20 * recency,
        4,
    )
    return item.model_copy(
        update={
            "recency_score": recency,
            "composite_score": composite,
        }
    )


def _merge_raw_hits(
    pool: dict[str, EvidenceItem],
    new_hits: list[RawSearchHit],
    *,
    profile: DomainProfile,
) -> None:
    for hit in new_hits:
        canon = canonicalize_url(hit.url)
        if not canon:
            continue
        domain = extract_domain(canon)
        snippet = sanitize_excerpt(hit.content)
        published_date = normalize_published_date(hit.published_date)

        if canon in pool:
            existing = pool[canon]
            if snippet and snippet not in existing.snippets:
                existing.snippets.append(snippet)
            existing.tavily_score = max(existing.tavily_score, hit.score)
            if published_date and not existing.published_date:
                existing.published_date = published_date
            if hit.title and existing.title == "Untitled":
                existing.title = sanitize_excerpt(hit.title)
            if hit.query and hit.query not in existing.matched_queries:
                existing.matched_queries.append(hit.query)
        else:
            pool[canon] = EvidenceItem(
                canonical_url=canon,
                original_url=hit.url.strip(),
                domain=domain,
                title=sanitize_excerpt(hit.title) or "Untitled",
                snippets=[snippet] if snippet else [],
                published_date=published_date,
                tavily_score=hit.score,
                authority_weight=profile.authority_weight_for(domain),
                is_trusted_domain=profile.is_trusted_domain(domain),
                matched_queries=[hit.query] if hit.query else [],
            )


def merge_and_rank_evidence(
    existing_pool: dict[str, EvidenceItem],
    new_hits: list[RawSearchHit],
    *,
    profile: DomainProfile,
    budget: ExecutionBudget,
    now: datetime | None = None,
) -> tuple[dict[str, EvidenceItem], list[EvidenceItem]]:
    """Deduplicate new hits into evidence_pool, score, filter, and assign stable S1..Sk IDs."""
    pool = {url: item.model_copy(deep=True) for url, item in existing_pool.items()}
    _merge_raw_hits(pool, new_hits, profile=profile)

    deduped = deduplicate_by_work(list(pool.values()), profile=profile, parse_date_fn=_parse_date)
    scored_pool = {item.canonical_url: _score_item(item, now=now) for item in deduped}
    all_sorted = sorted(
        scored_pool.values(),
        key=lambda item: (item.composite_score, item.tavily_score, item.authority_weight),
        reverse=True,
    )
    filtered = [item for item in all_sorted if item.tavily_score >= budget.min_relevance_score]
    # Preserve up to 3 top items if every hit scored slightly below threshold (avoids false emptiness).
    selected = select_diverse(filtered or all_sorted[:3], budget.max_evidence_items)

    ranked: list[EvidenceItem] = []
    for idx, item in enumerate(selected, start=1):
        assigned = item.model_copy(update={"source_id": f"S{idx}"})
        ranked.append(assigned)
        scored_pool[assigned.canonical_url] = assigned
    return scored_pool, ranked


def select_extract_candidates(
    ranked_evidence: list[EvidenceItem],
    *,
    extracted_urls: set[str],
    profile: DomainProfile,
    max_urls: int,
) -> list[str]:
    """Choose high-value unextracted URLs that need deeper content from Tavily Extract."""
    if max_urls <= 0:
        return []

    candidates: list[str] = []
    for item in ranked_evidence[: max(5, max_urls * 2)]:
        if item.canonical_url in extracted_urls or item.original_url in extracted_urls:
            continue
        if item.extracted_excerpts:
            continue
        snippet_len = sum(len(s) for s in item.snippets)
        is_primary = profile.is_primary_extract_domain(item.domain)
        is_thin = snippet_len < 450 or (is_primary and snippet_len < 900)
        # Bot walls can produce long but useless snippets, so length alone misses them.
        if is_thin or (item.is_trusted_domain and looks_degraded(item)):
            candidates.append(item.original_url)
        if len(candidates) >= max_urls:
            break
    return candidates
