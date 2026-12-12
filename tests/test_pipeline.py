"""Pipeline behaviour with fake retrievers and a fake LLM.

These tests pin the things that are easy to regress and expensive to notice in the eval:
mode dispatch (dense must not touch BM25), citation parsing, the abstention path, and the rule
that an answer without a valid marker is not considered grounded.
"""

from __future__ import annotations

import pytest

from app.config import RetrievalConfig
from app.generation.llm import LLMResult
from app.pipeline import NO_ANSWER, RagPipeline
from app.retrieval.types import ScoredChunk


def make_chunk(index: int) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"doc:p0{index}:c000",
        doc_id="doc",
        page=index,
        text=f"passage number {index} about attention",
        score=0.5,
        rank=index,
        source="fused",
    )


class RecordingDense:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 20) -> list[ScoredChunk]:
        self.calls.append((query, k))
        return [make_chunk(i) for i in range(1, k + 1)]


class RecordingBM25:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 20) -> list[ScoredChunk]:
        self.calls.append((query, k))
        # overlapping but not identical ordering vs dense, so fusion has work to do
        return [make_chunk(i) for i in range(3, k + 3)]


class RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def rerank(self, query: str, candidates, top_n: int = 5) -> list[ScoredChunk]:
        self.calls.append(len(candidates))
        return candidates[:top_n]


class FakeLLM:
    def __init__(self, reply: str = "Attention divides by sqrt(d_k) [1].", model: str = "fake-model"):
        self.reply = reply
        self.model = model
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> LLMResult:
        self.prompts.append(user)
        return LLMResult(text=self.reply, prompt_tokens=100, completion_tokens=10, model=self.model)


def build(
    mode: str, reply: str = "Attention divides by sqrt(d_k) [1].", model: str = "fake-model", **kwargs
) -> tuple:
    cfg = RetrievalConfig(name=mode, mode=mode, candidate_top_k=20, final_top_n=3, **kwargs)
    dense, bm25, reranker = RecordingDense(), RecordingBM25(), RecordingReranker()
    llm = FakeLLM(reply, model=model)
    pipeline = RagPipeline(cfg, dense, bm25, llm, reranker)
    return pipeline, dense, bm25, reranker, llm


def test_dense_mode_skips_bm25_and_reranker() -> None:
    pipeline, dense, bm25, reranker, _ = build("dense")

    pipeline.answer("question")

    assert dense.calls and not bm25.calls and not reranker.calls


def test_hybrid_mode_fuses_but_does_not_rerank() -> None:
    pipeline, dense, bm25, reranker, _ = build("hybrid")

    result = pipeline.answer("question")

    assert dense.calls and bm25.calls and not reranker.calls
    assert len(result.contexts) == 3  # final_top_n


def test_hybrid_rerank_feeds_the_candidate_set_to_the_cross_encoder() -> None:
    pipeline, _, _, reranker, _ = build("hybrid_rerank")

    result = pipeline.answer("question")

    assert reranker.calls == [20]  # 20 fused candidates, then cut to final_top_n=3
    assert len(result.contexts) == 3


def test_citations_are_parsed_and_out_of_range_markers_dropped() -> None:
    pipeline, *_ = build("hybrid", reply="Fact one [1]. Fact two [3]. Bogus [99].")

    result = pipeline.answer("question")

    assert result.markers == (1, 3)
    assert result.answerable is True


def test_answer_without_markers_is_not_grounded() -> None:
    pipeline, *_ = build("hybrid", reply="Attention is great, trust me.")

    result = pipeline.answer("question")

    assert result.markers == ()
    assert result.answerable is False


def test_abstention_sentinel_becomes_a_plain_refusal() -> None:
    pipeline, *_ = build("hybrid", reply="INSUFFICIENT_CONTEXT")

    result = pipeline.answer("question")

    assert result.answer == NO_ANSWER
    assert result.answerable is False


def test_cost_and_prompt_are_recorded() -> None:
    pipeline, *_ = build("hybrid_rerank", model="gemini-2.5-flash")

    result = pipeline.answer("Why sqrt(d_k)?")

    assert result.prompt_tokens == 100
    assert result.cost_usd == pytest.approx((100 * 0.30 + 10 * 2.50) / 1_000_000)
    assert "Why sqrt(d_k)?" in result.question
