"""Named experiment configurations.

The results table is generated from these, in order, so every row differs from the row above it
by exactly one change. That is what makes "reranking bought +0.07 faithfulness" a claim about
reranking rather than two unrelated runs compared after the fact.

    dense                 baseline: embeddings only, top-5, 500/50 chunks
    hybrid                + BM25, fused with RRF
    hybrid_rerank         + cross-encoder, 20 candidates -> 5
    hybrid_rerank_250_25  + smaller chunks (250/25), same retrieval stack
"""

from __future__ import annotations

from app.config import RetrievalConfig

BASELINE = RetrievalConfig(
    name="dense",
    mode="dense",
    candidate_top_k=20,
    final_top_n=5,
    chunk_size_tokens=500,
    chunk_overlap_tokens=50,
)

HYBRID = RetrievalConfig(
    name="hybrid",
    mode="hybrid",
    candidate_top_k=20,
    final_top_n=5,
    chunk_size_tokens=500,
    chunk_overlap_tokens=50,
)

HYBRID_RERANK = RetrievalConfig(
    name="hybrid_rerank",
    mode="hybrid_rerank",
    candidate_top_k=20,
    final_top_n=5,
    chunk_size_tokens=500,
    chunk_overlap_tokens=50,
)

SMALL_CHUNKS = RetrievalConfig(
    name="hybrid_rerank_250_25",
    mode="hybrid_rerank",
    candidate_top_k=20,
    final_top_n=5,
    chunk_size_tokens=250,
    chunk_overlap_tokens=25,
)

# order matters: the table reads as a sequence of single-variable changes
ORDER: tuple[str, ...] = (
    BASELINE.name,
    HYBRID.name,
    HYBRID_RERANK.name,
    SMALL_CHUNKS.name,
)

CONFIGS: dict[str, RetrievalConfig] = {
    config.name: config for config in (BASELINE, HYBRID, HYBRID_RERANK, SMALL_CHUNKS)
}


def get(name: str) -> RetrievalConfig:
    if name not in CONFIGS:
        raise KeyError(f"unknown config '{name}'; choose from {', '.join(ORDER)}")
    return CONFIGS[name]
