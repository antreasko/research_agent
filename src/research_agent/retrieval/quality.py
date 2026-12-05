"""Deterministic detection of degraded web pages (bot walls, captchas, truncated scrapes)."""

from __future__ import annotations

import re

from research_agent.models import EvidenceItem

DEGRADED_PAGE_RE = re.compile(
    r"captcha|are you a robot|verify (?:that )?you are (?:a )?human|unusual traffic"
    r"|access denied|enable javascript|checking your browser|request blocked"
    r"|please wait while we verify|cloudflare ray id",
    re.IGNORECASE,
)


def looks_degraded(item: EvidenceItem) -> bool:
    """Return True when a source's text shows signs of a bot wall or blocked scrape."""
    return bool(DEGRADED_PAGE_RE.search(item.combined_text()))
