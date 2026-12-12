"""Deterministic retrieval metrics: no LLM, no judge, no quota.

RAGAS measures the *answer*; these measure the *retrieval*. They are cheap enough to run on
every commit, deterministic, and they fail loudly when chunking or fusion regresses -- which is
exactly what you want before spending free-tier quota on a judged run.

Relevance is page-level: a hit counts if the retrieved chunk's page is one of the pages the
reference answer was written from. Chunk-level labels would be sharper but require hand-labelling
every chunk; page-level is what the test set can honestly support.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import mean


def recall_at_k(retrieved_pages: Sequence[int], relevant_pages: Iterable[int]) -> float:
    """Fraction of the relevant pages that appear in the retrieved set."""
    relevant = set(relevant_pages)
    if not relevant:
        return float("nan")  # unanswerable items are excluded by the caller
    return len(relevant & set(retrieved_pages)) / len(relevant)


def reciprocal_rank(retrieved_pages: Sequence[int], relevant_pages: Iterable[int]) -> float:
    """1 / rank of the first retrieved page that is relevant; 0 if none."""
    relevant = set(relevant_pages)
    if not relevant:
        return float("nan")
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant:
            return 1.0 / rank
    return 0.0


def aggregate(rows: Sequence[dict]) -> dict:
    """Rows need `retrieved_pages` and `source_pages`; unanswerable rows are skipped."""
    scored = [row for row in rows if row["source_pages"]]
    if not scored:
        return {"recall_at_5": float("nan"), "mrr": float("nan"), "items": 0}
    return {
        "recall_at_5": mean(recall_at_k(row["retrieved_pages"], row["source_pages"]) for row in scored),
        "mrr": mean(reciprocal_rank(row["retrieved_pages"], row["source_pages"]) for row in scored),
        "items": len(scored),
    }
