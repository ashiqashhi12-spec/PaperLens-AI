"""Hybrid fusion with Reciprocal Rank Fusion.

    score(d) = sum over lists L of 1 / (k + rank_L(d)),   rank 1-based, k = 60

Why RRF instead of adding scores: cosine lives in [-1, 1] while BM25 is unbounded and
corpus-dependent, so any weighted sum needs a per-corpus normalisation that has to be re-tuned
whenever the corpus changes. RRF consumes only ranks -- no tuning, no scale mismatch -- which
is why Elasticsearch, Weaviate and Qdrant all ship it as the default hybrid combiner.

k = 60 is the value from the original RRF paper: it damps the influence of deep ranks so that
one retriever appearing twice at position 40 cannot outrank a confident hit at position 1. It
is a config knob (`rrf_k`) so the evaluation can show whether it matters here.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.types import ScoredChunk


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    k: int = 60,
    limit: int | None = None,
) -> list[ScoredChunk]:
    if k < 1:
        raise ValueError("rrf k must be >= 1")

    scores: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}

    for hits in result_lists:
        # list order is authoritative (retrievers return best-first); `hit.rank` is carried
        # along for display but not trusted, so a mis-numbered retriever cannot skew fusion
        for position, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + position)
            # keep the highest-ranked copy of the payload (identical text, different source)
            if hit.chunk_id not in best or position < best[hit.chunk_id].rank:
                best[hit.chunk_id] = hit

    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    if limit is not None:
        order = order[:limit]

    return [
        best[chunk_id].with_rank(rank=rank, source="fused", score=scores[chunk_id])
        for rank, chunk_id in enumerate(order, start=1)
    ]
