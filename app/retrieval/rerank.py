"""Cross-encoder reranking.

A cross-encoder reads (query, chunk) *jointly*, so it can score relevance far more precisely
than a dot product between independently computed vectors. That precision costs a forward pass
per pair, so it can only ever be a second stage:

    bi-encoder    cheap recall over the whole corpus   -> top-20
    cross-encoder expensive precision over 20 pairs    -> top-5

ms-marco-MiniLM-L-6-v2 is 22M parameters, ~60-120 ms for 20 pairs on this laptop's CPU. The
expected effect on the evaluation is the largest of any single change, because the generator
only ever sees 5 chunks -- reranking changes *which* 5, not how many.
"""

from __future__ import annotations

from collections.abc import Sequence

from sentence_transformers import CrossEncoder

from app.config import configure_hf_cache
from app.retrieval.types import ScoredChunk


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        hf_home: str = ".cache/hf",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        cache = configure_hf_cache(hf_home)
        self.model_name = model_name
        self.batch_size = batch_size
        try:
            self.model = CrossEncoder(model_name, device=device, cache_dir=str(cache))
        except TypeError:
            # older sentence-transformers releases do not accept cache_dir
            self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_n: int = 5
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )

        order = sorted(
            range(len(candidates)),
            key=lambda i: (-float(scores[i]), candidates[i].chunk_id),
        )[:top_n]

        return [
            candidates[index].with_rank(rank=rank, source="rerank", score=float(scores[index]))
            for rank, index in enumerate(order, start=1)
        ]
