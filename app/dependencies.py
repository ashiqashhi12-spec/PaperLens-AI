"""Process-wide singletons, built once at startup.

Loading bge-small and the cross-encoder per request would add seconds of latency and thrash
memory, so FastAPI's lifespan builds them once and stashes them on `app.state`. This module is
also the seam tests use: they inject a fake `Services` and no model is ever loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from qdrant_client import QdrantClient

from app.config import RetrievalConfig, Settings, configure_hf_cache, get_settings
from app.core.errors import IndexNotReady, RetrievalError
from app.generation.llm import make_client
from app.ingestion import indexer
from app.ingestion.embedder import Embedder
from app.pipeline import RagPipeline
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.rerank import CrossEncoderReranker

PROCESSED = Path("data/processed")


@dataclass
class Services:
    settings: Settings
    config: RetrievalConfig
    pipeline: RagPipeline
    collection: str
    store: QdrantClient | None
    chunks: int

    def health(self) -> dict:
        points = 0
        status = "ok"
        if self.store is not None:
            try:
                if not self.store.collection_exists(self.collection):
                    status = "not_ready"
                else:
                    points = self.store.count(self.collection, exact=True).count
            except Exception:
                status = "degraded"
        if points == 0 or self.chunks == 0:
            status = "not_ready"
        return {
            "status": status,
            "collection": self.collection,
            "points": points,
            "bm25_chunks": self.chunks,
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.pipeline.llm.model,
            "version": "0.1.0",
        }


def chunks_path(config: RetrievalConfig) -> Path:
    return PROCESSED / f"chunks_{config.chunk_size_tokens}_{config.chunk_overlap_tokens}.jsonl"


def build_services(
    settings: Settings | None = None,
    config: RetrievalConfig | None = None,
    with_llm: bool = True,
) -> Services:
    settings = settings or get_settings()
    config = config or RetrievalConfig.from_settings(settings)
    configure_hf_cache(settings.hf_home)

    path = chunks_path(config)
    if not path.exists():
        raise IndexNotReady(
            f"{path} not found",
            hint=f"build it with:  python -m scripts.ingest --chunk-size "
            f"{config.chunk_size_tokens} --overlap {config.chunk_overlap_tokens}",
        )
    bm25 = BM25Retriever.from_jsonl(path)

    embedder = Embedder(settings.embed_model, settings.hf_home)
    collection = config.collection(settings.qdrant_collection_prefix)

    try:
        store = indexer.connect(settings.qdrant_url)
        if not store.collection_exists(collection):
            raise IndexNotReady(
                f"collection '{collection}' does not exist",
                hint="start Qdrant (docker compose up -d qdrant) and run: python -m scripts.ingest",
            )
        points = store.count(collection, exact=True).count
    except IndexNotReady:
        raise
    except Exception as exc:
        raise RetrievalError(
            f"cannot reach Qdrant at {settings.qdrant_url}: {exc}",
            hint="is the container up?  docker compose up -d qdrant",
        ) from exc

    if points == 0:
        raise IndexNotReady(
            f"collection '{collection}' is empty", hint="run: python -m scripts.ingest"
        )

    dense = DenseRetriever(store, collection, embedder)
    reranker = (
        CrossEncoderReranker(settings.rerank_model, settings.hf_home)
        if config.uses_rerank
        else None
    )
    llm = make_client(settings) if with_llm else None

    return Services(
        settings=settings,
        config=config,
        pipeline=RagPipeline(config, dense, bm25, llm, reranker),
        collection=collection,
        store=store,
        chunks=len(bm25),
    )


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        startup_error = getattr(request.app.state, "startup_error", None)
        raise IndexNotReady(
            "service is not ready",
            hint=str(startup_error) if startup_error else "check the startup logs",
        )
    return services
