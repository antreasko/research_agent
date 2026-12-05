"""Lightweight maximal-marginal-relevance (MMR) selection to avoid one story filling the sources."""

from __future__ import annotations

import math
import re
from collections import Counter

from research_agent.models import EvidenceItem

# Weight of the redundancy penalty relative to the composite score. Articles about the same news
# event score ~0.15-0.35 cosine vs ~0.03 for unrelated trials, so 0.75 lets about two per event in.
DIVERSITY_PENALTY = 0.75
LEAD_SNIPPET_CHARS = 400
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,}")
STOPWORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "was",
        "were",
        "are",
        "has",
        "have",
        "had",
        "its",
        "into",
        "after",
        "than",
        "not",
        "but",
        "also",
        "more",
        "less",
        "over",
        "per",
        "vs",
        "versus",
        "who",
        "which",
        "their",
        "they",
        "been",
        "patients",
        "study",
    ]
)


def _tokens(item: EvidenceItem) -> list[str]:
    """Tokenize title plus lead snippet, the parts that identify what a page is about."""
    lead = item.snippets[0][:LEAD_SNIPPET_CHARS] if item.snippets else ""
    text = f"{item.title} {lead}".lower()
    return [tok for tok in TOKEN_RE.findall(text) if tok not in STOPWORDS]


def _tfidf_vectors(items: list[EvidenceItem]) -> list[dict[str, float]]:
    """Build TF-IDF vectors so shared rare terms (drug or trial names) dominate similarity."""
    token_lists = [_tokens(item) for item in items]
    doc_freq = Counter(tok for toks in token_lists for tok in set(toks))
    n_docs = len(items)
    vectors: list[dict[str, float]] = []
    for toks in token_lists:
        counts = Counter(toks)
        vectors.append(
            {tok: count * math.log((1 + n_docs) / doc_freq[tok]) for tok, count in counts.items()}
        )
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Return cosine similarity of two sparse vectors."""
    dot = sum(weight * b.get(tok, 0.0) for tok, weight in a.items())
    norm = math.sqrt(sum(w * w for w in a.values())) * math.sqrt(sum(w * w for w in b.values()))
    return dot / norm if norm else 0.0


def select_diverse(
    items: list[EvidenceItem],
    k: int,
    *,
    penalty: float = DIVERSITY_PENALTY,
) -> list[EvidenceItem]:
    """Greedily pick `k` items maximizing composite score minus redundancy with picked items.

    Args:
        items: Candidates already sorted by composite score (best first).
        k: Number of items to keep.
        penalty: Weight of the maximum similarity to an already selected item.

    Returns:
        Selected items in selection order.
    """
    if k <= 0 or not items:
        return []
    vectors = _tfidf_vectors(items)
    remaining = list(range(len(items)))
    chosen: list[int] = []
    while remaining and len(chosen) < k:
        best_idx = max(
            remaining,
            key=lambda i: (
                items[i].composite_score
                - penalty * max((_cosine(vectors[i], vectors[j]) for j in chosen), default=0.0)
            ),
        )
        chosen.append(best_idx)
        remaining.remove(best_idx)
    return [items[i] for i in chosen]
