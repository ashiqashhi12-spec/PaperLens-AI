"""Shared retrieval data structures.

Every retriever returns `ScoredChunk`, so fusion never needs to know where a candidate came
from, and the reranker never needs to know how it was found. `rank` is 1-based and is what
RRF consumes -- the scores themselves are not comparable across retrievers (cosine lives in
[-1, 1], BM25 is unbounded).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

Source = Literal["dense", "bm25", "fused", "rerank"]


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float
    rank: int
    source: Source

    def with_rank(self, rank: int, source: Source | None = None, score: float | None = None):
        return replace(
            self,
            rank=rank,
            source=source or self.source,
            score=self.score if score is None else score,
        )
