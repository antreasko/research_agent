"""Deterministic citation validation and quote-in-source grounding."""

from research_agent.validation.citations import validate_and_render_citations
from research_agent.validation.quotes import match_quote_in_source, normalize_for_matching

__all__ = [
    "match_quote_in_source",
    "normalize_for_matching",
    "validate_and_render_citations",
]
