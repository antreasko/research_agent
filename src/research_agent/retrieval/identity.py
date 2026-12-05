"""Scholarly work identity extraction and title-based cross-domain deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

from research_agent.config import DomainProfile
from research_agent.models import EvidenceItem

TITLE_SIMILARITY_THRESHOLD = 0.95
MIN_TITLE_WORDS = 4
MIN_TITLE_CHARS = 25

GENERIC_TITLES = frozenset(
    [
        "untitled",
        "pubmed",
        "pmc",
        "pubmed central",
        "sciencedirect",
        "clinicaltrials",
        "clinicaltrials gov",
        "clinical trial",
        "clinical study",
        "full text",
        "abstract",
        "article",
        "home",
        "fda",
        "ema",
        "europe pmc",
    ]
)

# Common trailing site branding appended by publishers/aggregators to article titles.
PUBLISHER_SUFFIX_RE = re.compile(
    r"\s*[-|–—:]\s*(?:pubmed(?:\s+central)?|pmc|sciencedirect|europe\s+pmc|"
    r"clinicaltrials\.gov|fda|ema|nature(?:\s+medicine)?|nejm|the\s+lancet|"
    r"jama(?:\s+oncology)?|journal\s+of\s+clinical\s+oncology|asco\s+publications)\s*$",
    re.IGNORECASE,
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
WHITESPACE_RE = re.compile(r"\s+")

PMID_URL_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{6,9})(?:/|$|\?)", re.IGNORECASE)
PMID_TEXT_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)
PMCID_RE = re.compile(r"\b(PMC\d{5,10})\b", re.IGNORECASE)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>\]\)]+)", re.IGNORECASE)
NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
PII_URL_RE = re.compile(r"/pii/(S[0-9A-Z]{10,20})(?:/|$|\?)", re.IGNORECASE)


@dataclass(frozen=True)
class WorkIdentifiers:
    """Extracted scholarly identifiers for a retrieved source."""

    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    nct: str | None = None
    pii: str | None = None

    def _ordered_keys(self) -> list[str]:
        """Return non-empty identifier keys in priority order."""
        pairs = (
            ("doi", self.doi),
            ("pmid", self.pmid),
            ("pmcid", self.pmcid),
            ("nct", self.nct),
            ("pii", self.pii),
        )
        return [f"{prefix}:{value}" for prefix, value in pairs if value]

    def primary_key(self) -> str | None:
        """Return the highest-priority canonical identifier key, if any."""
        keys = self._ordered_keys()
        return keys[0] if keys else None

    def all_keys(self) -> set[str]:
        """Return all extracted identifier keys for cross-source intersection checks."""
        return set(self._ordered_keys())


def extract_work_identifiers(url: str, text: str = "") -> WorkIdentifiers:
    """Extract PMID, PMCID, DOI, NCT, and ScienceDirect PII from URL and text."""
    combined = f"{url}\n{text}"

    pmid_match = PMID_URL_RE.search(url) or PMID_TEXT_RE.search(text)
    pmcid_match = PMCID_RE.search(combined)
    doi_match = DOI_RE.search(combined)
    nct_match = NCT_RE.search(combined)
    pii_match = PII_URL_RE.search(url)

    doi = doi_match.group(1).rstrip(".,;:)").lower() if doi_match else None
    return WorkIdentifiers(
        pmid=pmid_match.group(1) if pmid_match else None,
        pmcid=pmcid_match.group(1).upper() if pmcid_match else None,
        doi=doi,
        nct=nct_match.group(1).upper() if nct_match else None,
        pii=pii_match.group(1).upper() if pii_match else None,
    )


def normalize_title(title: str) -> str:
    """Strip publisher suffixes and normalize case, unicode, and punctuation."""
    cleaned = unicodedata.normalize("NFKC", title).strip()
    # Strip stacked suffixes such as "Article Title - PMC - PubMed"
    while True:
        updated = PUBLISHER_SUFFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = NON_ALNUM_RE.sub(" ", cleaned.lower())
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def is_meaningful_title(normalized_title: str) -> bool:
    """Return True only when a normalized title is specific enough for safe deduplication."""
    if not normalized_title or normalized_title in GENERIC_TITLES:
        return False
    return (
        len(normalized_title) >= MIN_TITLE_CHARS
        and len(normalized_title.split()) >= MIN_TITLE_WORDS
    )


def build_work_key(url: str, title: str, text: str = "", *, fallback_url: str = "") -> str:
    """Build a canonical work key from extracted IDs, meaningful normalized title, or URL."""
    id_key = extract_work_identifiers(url, text).primary_key()
    if id_key:
        return id_key
    norm_title = normalize_title(title)
    if is_meaningful_title(norm_title):
        return f"title:{norm_title}"
    return f"url:{fallback_url or url.strip().lower()}"


def titles_match(title_a: str, title_b: str) -> bool:
    """Return True when two meaningful normalized titles are identical or >= 0.95 similar."""
    norm_a = normalize_title(title_a)
    norm_b = normalize_title(title_b)
    if not (is_meaningful_title(norm_a) and is_meaningful_title(norm_b)):
        return False
    if norm_a == norm_b:
        return True
    return SequenceMatcher(None, norm_a, norm_b).ratio() >= TITLE_SIMILARITY_THRESHOLD


def sources_represent_same_work(
    *,
    url_a: str,
    title_a: str,
    text_a: str,
    url_b: str,
    title_b: str,
    text_b: str,
) -> bool:
    """Return True if two sources share a scholarly identifier or matching meaningful title."""
    ids_a = extract_work_identifiers(url_a, text_a).all_keys()
    ids_b = extract_work_identifiers(url_b, text_b).all_keys()
    if ids_a and ids_b and not ids_a.isdisjoint(ids_b):
        return True
    return titles_match(title_a, title_b)


def _preference_rank(
    item: EvidenceItem, profile: DomainProfile
) -> tuple[int, int, float, int, int, float]:
    """Rank duplicate candidates by trusted/primary domain, full text richness, and score."""
    return (
        int(item.is_trusted_domain),
        int(profile.is_primary_extract_domain(item.domain)),
        item.authority_weight,
        int(bool(item.extracted_excerpts)),
        len(item.combined_text()),
        item.tavily_score,
    )


def _pick_earliest_date(
    dates: list[str | None],
    parse_date_fn: Callable[[str | None], datetime | None],
) -> str | None:
    """Select the earliest parseable publication date string from a list of candidates."""
    valid = [d for d in dates if d and d.strip()]
    if not valid:
        return None
    parsed: list[tuple[datetime, str]] = []
    for raw in valid:
        dt = parse_date_fn(raw)
        if dt is not None:
            parsed.append((dt, raw))
    if parsed:
        parsed.sort(key=lambda pair: pair[0])
        return parsed[0][1]
    return valid[0]


def _extend_unique(target: list[str], additions: list[str]) -> None:
    for value in additions:
        if value and value not in target:
            target.append(value)


def _merge_cluster(
    cluster: list[EvidenceItem],
    *,
    profile: DomainProfile,
    parse_date_fn: Callable[[str | None], datetime | None],
) -> EvidenceItem:
    """Merge duplicate items representing the same scholarly work into one preferred record."""
    ordered = sorted(cluster, key=lambda item: _preference_rank(item, profile), reverse=True)
    primary = ordered[0].model_copy(deep=True)

    snippets = list(primary.snippets)
    excerpts = list(primary.extracted_excerpts)
    matched_queries = list(primary.matched_queries)
    alt_urls = list(primary.alternate_urls)
    seen_urls = {primary.original_url, primary.canonical_url, *alt_urls}

    for other in ordered[1:]:
        _extend_unique(snippets, other.snippets)
        _extend_unique(excerpts, other.extracted_excerpts)
        _extend_unique(matched_queries, other.matched_queries)
        for candidate_url in (other.original_url, *other.alternate_urls):
            if candidate_url and candidate_url not in seen_urls:
                alt_urls.append(candidate_url)
                seen_urls.add(candidate_url)

    work_key = build_work_key(
        primary.original_url,
        primary.title,
        "\n".join([*excerpts, *snippets]),
        fallback_url=primary.canonical_url,
    )
    return primary.model_copy(
        update={
            "work_key": work_key,
            "snippets": snippets,
            "extracted_excerpts": excerpts,
            "matched_queries": matched_queries,
            "alternate_urls": alt_urls,
            "tavily_score": max(item.tavily_score for item in ordered),
            "published_date": _pick_earliest_date(
                [item.published_date for item in ordered], parse_date_fn
            ),
        }
    )


def deduplicate_by_work(
    items: list[EvidenceItem],
    *,
    profile: DomainProfile,
    parse_date_fn: Callable[[str | None], datetime | None],
) -> list[EvidenceItem]:
    """Group evidence items by scholarly work identity and merge duplicate records."""
    clusters: list[list[EvidenceItem]] = []
    for item in items:
        item_text = item.combined_text()
        matched_cluster: list[EvidenceItem] | None = None
        for cluster in clusters:
            if any(
                sources_represent_same_work(
                    url_a=item.original_url,
                    title_a=item.title,
                    text_a=item_text,
                    url_b=existing.original_url,
                    title_b=existing.title,
                    text_b=existing.combined_text(),
                )
                for existing in cluster
            ):
                matched_cluster = cluster
                break
        if matched_cluster is not None:
            matched_cluster.append(item)
        else:
            clusters.append([item])

    return [
        _merge_cluster(cluster, profile=profile, parse_date_fn=parse_date_fn)
        for cluster in clusters
    ]
