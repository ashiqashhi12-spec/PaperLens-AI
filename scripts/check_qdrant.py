"""Vector-store connectivity check.

    python -m scripts.check_qdrant

Run this before debugging anything else. The three failures worth distinguishing are
"container not up", "collection not created yet" and "collection exists but is empty", and
print lines below tell them apart. Most "retrieval returns nothing" reports are one of those
three wearing a disguise.
"""

from __future__ import annotations

import sys

import httpx
from qdrant_client import QdrantClient

from app.config import RetrievalConfig, get_settings


def main() -> int:
    settings = get_settings()
    config = RetrievalConfig.from_settings(settings)
    collection = config.collection(settings.qdrant_collection_prefix)

    # REST root reports the server version; httpx is already a dependency (FastAPI test client)
    try:
        with httpx.Client(timeout=5.0) as http:
            version = http.get(f"{settings.qdrant_url}/").json().get("version", "?")
    except Exception as exc:
        print(f"[FAIL] Qdrant not reachable at {settings.qdrant_url}")
        print(f"       {type(exc).__name__}: {exc}")
        print("       bring it up with:  docker compose up -d qdrant")
        return 1

    print(f"[ok]   Qdrant v{version} at {settings.qdrant_url}")

    client = QdrantClient(url=settings.qdrant_url, timeout=5)
    existing = sorted(c.name for c in client.get_collections().collections)
    print(f"[ok]   collections: {existing or '(none yet)'}")

    if collection in existing:
        points = client.count(collection_name=collection, exact=True).count
        print(f"[ok]   '{collection}': {points} points")
        vectors = client.get_collection(collection).config.params.vectors
        size = getattr(vectors, "size", "?")
        print(f"[ok]   vector size {size}, distance {getattr(vectors, 'distance', '?')}")
    else:
        print(f"[..]   '{collection}' does not exist yet -- expected before step 4")

    print(f"\n       next: {config.describe()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
