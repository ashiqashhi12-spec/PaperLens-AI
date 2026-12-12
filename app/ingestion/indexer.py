"""Write chunks + vectors into Qdrant.

One collection per chunking configuration (`attn_500_50`, `attn_250_25`). That is the
experiment boundary: configurations never share storage, and "rebuild the 250/25 index" is one
command rather than an in-place mutation. Reingestion drops and recreates, so the index is
always a pure function of (PDF, chunk config, embedding model).

Payload carries `text` next to the vector. At 150 points the duplication is cheaper than a
second round trip to chunks.jsonl, and it means the retrieval layer needs exactly one service.
"""

from __future__ import annotations

import uuid

import numpy as np
from qdrant_client import QdrantClient, models

# stable UUIDs: Qdrant point ids must be uint64 or UUID, and uuid5 of the chunk_id keeps
# re-ingestion idempotent instead of appending duplicates
_ID_NAMESPACE = uuid.UUID("6f1b6c1e-9d1a-4f6e-9f1c-2a7f3c5d8e01")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def connect(url: str, timeout: float = 10.0) -> QdrantClient:
    return QdrantClient(url=url, timeout=timeout)


def ensure_collection(
    client: QdrantClient, name: str, dim: int, recreate: bool = True
) -> None:
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
    # keyword index on doc_id: cheap now, and makes per-document filtering possible later
    client.create_payload_index(
        collection_name=name,
        field_name="doc_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def upsert_chunks(
    client: QdrantClient,
    collection: str,
    chunks: list,
    vectors: np.ndarray,
    batch_size: int = 128,
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")

    written = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start: start + batch_size]
        points = [
            models.PointStruct(
                id=point_id(chunk.chunk_id),
                vector=vectors[start + offset].tolist(),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "text": chunk.text,
                },
            )
            for offset, chunk in enumerate(batch)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        written += len(points)
    return written
