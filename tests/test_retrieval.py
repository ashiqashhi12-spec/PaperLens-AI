"""Fusion invariants. Pure functions over lists -- no models, no network, no Qdrant."""

from __future__ import annotations

from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.types import ScoredChunk


def hit(chunk_id: str, rank: int, source: str = "dense", score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        doc_id="doc",
        page=1,
        text=f"text of {chunk_id}",
        score=score,
        rank=rank,
        source=source,  # type: ignore[arg-type]
    )


def test_document_found_by_both_retrievers_wins() -> None:
    dense = [hit("a", 1), hit("b", 2)]
    bm25 = [hit("b", 1, "bm25"), hit("c", 2, "bm25")]

    fused = reciprocal_rank_fusion([dense, bm25], k=60)

    # b is rank 2 + rank 1; a and c are each in one list only
    assert [f.chunk_id for f in fused][0] == "b"
    assert fused[0].score == 1 / 62 + 1 / 61


def test_ranks_start_at_one() -> None:
    fused = reciprocal_rank_fusion([[hit("a", 1)]], k=60)

    assert fused[0].rank == 1
    assert round(fused[0].score, 6) == round(1 / 61, 6)


def test_k_damps_deep_ranks() -> None:
    # position in the list is what RRF consumes, so a rank-40 hit needs 39 hits before it
    deep = [hit(f"x{i}", i) for i in range(1, 40)] + [hit("b", 40)]
    shallow = [hit("a", 1)]

    small_k = reciprocal_rank_fusion([shallow, deep], k=1)
    large_k = reciprocal_rank_fusion([shallow, deep], k=60)

    assert small_k[0].chunk_id == "a"
    assert large_k[0].chunk_id == "a"

    def score_of(fused, chunk_id: str) -> float:
        return next(f.score for f in fused if f.chunk_id == chunk_id)

    small_gap = score_of(small_k, "a") - score_of(small_k, "b")
    large_gap = score_of(large_k, "a") - score_of(large_k, "b")
    # a large k compresses the gap between rank 1 and rank 40
    assert large_gap < small_gap


def test_fusion_is_deterministic_on_ties() -> None:
    first = reciprocal_rank_fusion([[hit("b", 1)], [hit("a", 1)]], k=60)
    second = reciprocal_rank_fusion([[hit("a", 1)], [hit("b", 1)]], k=60)

    assert [f.chunk_id for f in first] == [f.chunk_id for f in second] == ["a", "b"]


def test_limit_is_respected_and_source_is_fused() -> None:
    fused = reciprocal_rank_fusion([[hit(c, i) for i, c in enumerate("abcdef", 1)]], k=60, limit=3)

    assert len(fused) == 3
    assert all(f.source == "fused" for f in fused)


def test_empty_input_returns_empty() -> None:
    assert reciprocal_rank_fusion([[], []], k=60) == []
