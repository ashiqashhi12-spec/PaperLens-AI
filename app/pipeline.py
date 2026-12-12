"""The one orchestration path: retrieve -> fuse -> rerank -> prompt -> answer -> citations.

Both `POST /ask` and the RAGAS harness call `RagPipeline.answer`. There is deliberately no
"eval mode" branch: if the harness measured something different from what the API serves, the
results table would be decoration.

The mode switch lives in `RetrievalConfig`, which is why the baseline (dense only) and the
production configuration (hybrid + rerank) are the same code with a different value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import RetrievalConfig
from app.core.telemetry import StageTimer, estimate_cost_usd
from app.generation.llm import LLMClient
from app.generation.prompts import INSUFFICIENT_CONTEXT, SYSTEM_PROMPT, build_user_prompt
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.rerank import CrossEncoderReranker
from app.retrieval.types import ScoredChunk

_MARKER = re.compile(r"\[(\d+)\]")

NO_ANSWER = "I don't have enough information in the provided context to answer that."


@dataclass(frozen=True, slots=True)
class AskResult:
    question: str
    answer: str
    answerable: bool
    contexts: tuple[ScoredChunk, ...]
    markers: tuple[int, ...]
    timings_ms: dict[str, float]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str
    config: str


class RagPipeline:
    def __init__(
        self,
        config: RetrievalConfig,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        llm: LLMClient,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.config = config
        self.dense = dense
        self.bm25 = bm25
        self.llm = llm
        self.reranker = reranker

    # -- retrieval -------------------------------------------------------

    def _retrieve(self, question: str, k: int) -> list[ScoredChunk]:
        cfg = self.config
        if cfg.mode == "dense":  # baseline: no lexical half, no rerank
            return self.dense.search(question, k)

        width = max(cfg.candidate_top_k, k)
        fused = reciprocal_rank_fusion(
            [self.dense.search(question, width), self.bm25.search(question, width)],
            k=cfg.rrf_k,
            limit=width if cfg.uses_rerank else k,
        )
        if cfg.uses_rerank and self.reranker is not None:
            return self.reranker.rerank(question, fused, top_n=k)
        return fused

    # -- end to end ------------------------------------------------------

    def retrieve(self, question: str, top_n: int | None = None) -> tuple[list[ScoredChunk], dict]:
        """Retrieval only: used by the retrieval metrics that must run without an LLM."""
        timer = StageTimer()
        k = min(top_n or self.config.final_top_n, self.config.candidate_top_k)
        with timer.stage("retrieve"):
            hits = self._retrieve(question, k)
        return hits, timer.timings_ms

    def answer(self, question: str, top_n: int | None = None) -> AskResult:
        timer = StageTimer()
        k = min(top_n or self.config.final_top_n, self.config.candidate_top_k)

        with timer.stage("retrieve"):
            hits = self._retrieve(question, k)

        if not hits:
            return AskResult(
                question=question,
                answer=NO_ANSWER,
                answerable=False,
                contexts=(),
                markers=(),
                timings_ms=timer.timings_ms,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                model=self.llm.model,
                config=self.config.name,
            )

        with timer.stage("generate"):
            completion = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits))

        text = completion.text.strip()
        abstained = text.upper().startswith(INSUFFICIENT_CONTEXT)
        markers = tuple(
            sorted({int(m) for m in _MARKER.findall(text) if 1 <= int(m) <= len(hits)})
        )
        # an answer with no valid marker is ungrounded, whatever it says
        answerable = not abstained and bool(markers)

        return AskResult(
            question=question,
            answer=NO_ANSWER if abstained else text,
            answerable=answerable,
            contexts=tuple(hits),
            markers=markers,
            timings_ms=timer.timings_ms,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost_usd=estimate_cost_usd(
                completion.model, completion.prompt_tokens, completion.completion_tokens
            ),
            model=completion.model,
            config=self.config.name,
        )
