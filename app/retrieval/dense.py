"""Dense retrieval against Qdrant.

The query is embedded with bge's instruction prefix (see `Embedder.embed_query`), then matched
by cosine distance against the normalised chunk vectors. `with_payload=True` returns the chunk
text in the same round trip, so there is no second lookup for the generator.
"""

from __future__ import annotations

from qdrant_client import QdrantClient

from app.ingestion.embedder import Embedder
from app.retrieval.types import ScoredChunk


class DenseRetriever:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder

    def search(self, query: str, k: int = 20) -> list[ScoredChunk]:
        vector = self.embedder.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=k,
            with_payload=True,
            with_vectors=False,
        )

        hits: list[ScoredChunk] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            hits.append(
                ScoredChunk(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    doc_id=str(payload.get("doc_id", "")),
                    page=int(payload.get("page", 0)),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    rank=rank,
                    source="dense",
                )
            )
        return hits
