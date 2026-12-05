"""Evidence curation, work deduplication, ranking, and context packing."""

from research_agent.retrieval.context import (
    UNTRUSTED_DATA_DIRECTIVE,
    build_static_system_prefix,
    pack_evidence_for_assessment,
    pack_evidence_for_synthesis,
)
from research_agent.retrieval.curation import (
    canonicalize_url,
    compute_recency_score,
    extract_domain,
    merge_and_rank_evidence,
    sanitize_excerpt,
    select_extract_candidates,
)
from research_agent.retrieval.identity import (
    build_work_key,
    deduplicate_by_work,
    extract_work_identifiers,
    normalize_title,
    sources_represent_same_work,
)

__all__ = [
    "UNTRUSTED_DATA_DIRECTIVE",
    "build_static_system_prefix",
    "build_work_key",
    "canonicalize_url",
    "compute_recency_score",
    "deduplicate_by_work",
    "extract_domain",
    "extract_work_identifiers",
    "merge_and_rank_evidence",
    "normalize_title",
    "pack_evidence_for_assessment",
    "pack_evidence_for_synthesis",
    "sanitize_excerpt",
    "select_extract_candidates",
    "sources_represent_same_work",
]
