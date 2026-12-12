"""Configuration: one source of truth for deployment settings and experiment knobs.

Two objects, deliberately separate:

``Settings``
    Deployment facts -- provider, keys, URLs, model ids. Read once from the environment
    / ``.env`` and cached. Anything that differs between laptop, Docker and CI lives here.

``RetrievalConfig``
    The experiment switch -- mode, top-k, RRF constant, chunk geometry. Built explicitly by
    the API and by the evaluation harness. Because the config is a *value* rather than a
    branch inside the retrieval code, the baseline row and the improved row in the results
    table differ by exactly one field, and both run through the same code path.

The collection name is derived from the chunk geometry, never configured by hand: one
collection per chunking config, and no way for ``.env`` to disagree with the ingester about
where the vectors went.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]

# bge-small-en-v1.5 truncates at 512 tokens; a chunk budget above that would be silently cut
EMBED_MAX_TOKENS = 512


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- generation ---
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # separate judge: using the generation model to grade itself is self-preference bias, and
    # flash-lite also stretches the free-tier quota across ~4 judge calls per sample
    judge_model: str = "gemini-2.5-flash-lite"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # --- vector store ---
    # 127.0.0.1, not localhost: on Windows localhost resolves to ::1 first, the container
    # listens on IPv4 only, and every request pays a ~2 s fallback (measured: 2097 ms -> 66 ms)
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection_prefix: str = "attn"

    # --- models (free, open weights) ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    hf_home: str = ".cache/hf"

    # --- retrieval defaults = the "production" configuration ---
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    candidate_top_k: int = Field(default=20, ge=1, le=200)
    final_top_n: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)

    # --- chunking defaults = the baseline ---
    chunk_size_tokens: int = Field(default=500, ge=50, le=EMBED_MAX_TOKENS)
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=256)

    log_level: str = "INFO"

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _empty_key_is_none(cls, value: object) -> object:
        """`.env.example` ships an empty key; '' must not look like a configured key."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def hf_cache_dir(self) -> Path:
        """Absolute model cache path, passed explicitly to every from_pretrained call."""
        return Path(self.hf_home).resolve()


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """One row of the results table: a named, fully specified retrieval strategy."""

    name: str
    mode: RetrievalMode = "hybrid_rerank"
    candidate_top_k: int = 20
    final_top_n: int = 5
    rrf_k: int = 60
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50

    def __post_init__(self) -> None:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"overlap ({self.chunk_overlap_tokens}) must be smaller than chunk size "
                f"({self.chunk_size_tokens}), otherwise chunking cannot make progress"
            )
        if self.chunk_size_tokens > EMBED_MAX_TOKENS:
            raise ValueError(
                f"chunk size {self.chunk_size_tokens} exceeds the embedding model window "
                f"({EMBED_MAX_TOKENS}); the tail would be silently truncated"
            )
        if self.final_top_n > self.candidate_top_k:
            raise ValueError(
                f"final_top_n ({self.final_top_n}) > candidate_top_k "
                f"({self.candidate_top_k}); nothing to rerank down from"
            )

    # -- derived facts, so callers never re-derive them by hand --

    def collection(self, prefix: str = "attn") -> str:
        """Vectors are a function of chunk geometry only -- retrieval mode does not move them."""
        return f"{prefix}_{self.chunk_size_tokens}_{self.chunk_overlap_tokens}"

    @property
    def uses_dense(self) -> bool:
        return True

    @property
    def uses_bm25(self) -> bool:
        return self.mode in ("hybrid", "hybrid_rerank")

    @property
    def uses_rerank(self) -> bool:
        return self.mode == "hybrid_rerank"

    def with_chunks(self, size: int, overlap: int) -> RetrievalConfig:
        return replace(self, chunk_size_tokens=size, chunk_overlap_tokens=overlap)

    def describe(self) -> str:
        parts = ["dense"]
        if self.uses_bm25:
            parts.append("bm25")
        stages = " + ".join(parts)
        if self.uses_rerank:
            stages += f" -> rerank {self.candidate_top_k}->{self.final_top_n}"
        return (
            f"{self.name}: {stages}, chunks {self.chunk_size_tokens}/"
            f"{self.chunk_overlap_tokens}, rrf_k={self.rrf_k}"
        )

    @classmethod
    def from_settings(cls, settings: Settings, name: str | None = None) -> RetrievalConfig:
        return cls(
            name=name or settings.retrieval_mode,
            mode=settings.retrieval_mode,
            candidate_top_k=settings.candidate_top_k,
            final_top_n=settings.final_top_n,
            rrf_k=settings.rrf_k,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached so the .env file is parsed once per process, not per request."""
    return Settings()


def configure_hf_cache(hf_home: str) -> Path:
    """Point HuggingFace at an in-project cache before any model or tokenizer loads.

    Must run before the first ``transformers`` / ``sentence_transformers`` call: those read
    HF_HOME once, so setting it later sends the download to the user profile instead (and on
    a locked-down machine that fails). Kept in config because it is deployment, not model code.
    """
    cache = Path(hf_home).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    # Windows without Developer Mode cannot symlink; the warning is noise, the fallback is fine
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return cache
