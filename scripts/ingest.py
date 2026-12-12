"""Build the vector index for one chunking configuration.

    python -m scripts.ingest                                    # 500/50 -> attn_500_50
    python -m scripts.ingest --chunk-size 250 --overlap 25      # attn_250_25
    python -m scripts.ingest --no-upsert                        # chunk + embed, Qdrant not needed

load -> chunk -> embed -> upsert, then write data/processed/chunks_<cfg>.jsonl plus a
manifest. Counts and timings are printed because a chunk count that halves after a loader
change is a parsing regression, and it is much cheaper to notice here than during evaluation.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from transformers import AutoTokenizer

from app.config import RetrievalConfig, configure_hf_cache, get_settings
from app.ingestion import indexer
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import Embedder
from app.ingestion.loader import load_pdf

RAW = Path("data/raw")
PROCESSED = Path("data/processed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant")
    parser.add_argument("--pdf", type=Path, default=None, help="single PDF; default: all in data/raw")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument(
        "--no-upsert", action="store_true", help="skip Qdrant (offline chunking smoke test)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = get_settings()
    # before AutoTokenizer/SentenceTransformer touch the hub
    configure_hf_cache(settings.hf_home)

    cfg = RetrievalConfig.from_settings(settings)
    if args.chunk_size is not None or args.overlap is not None:
        cfg = cfg.with_chunks(
            args.chunk_size if args.chunk_size is not None else cfg.chunk_size_tokens,
            args.overlap if args.overlap is not None else cfg.chunk_overlap_tokens,
        )

    pdfs = [args.pdf] if args.pdf else sorted(RAW.glob("*.pdf"))
    pdfs = [p for p in pdfs if p.exists()]
    if not pdfs:
        print(f"[FAIL] no PDFs in {RAW}/ -- run: python -m scripts.download_pdf")
        return 1

    # --- load ---
    started = time.perf_counter()
    pages = []
    for pdf in pdfs:
        pages.extend(load_pdf(pdf))
    load_s = time.perf_counter() - started
    if not pages:
        print("[FAIL] no text extracted")
        return 1

    # --- chunk ---
    tokenizer = AutoTokenizer.from_pretrained(
        settings.embed_model, cache_dir=str(settings.hf_cache_dir)
    )
    started = time.perf_counter()
    chunks = chunk_pages(pages, cfg, tokenizer)
    chunk_s = time.perf_counter() - started
    if not chunks:
        print("[FAIL] produced zero chunks")
        return 1

    # hard invariant: a chunk bigger than the model window would be silently truncated
    oversized = [c.chunk_id for c in chunks if c.token_count > cfg.chunk_size_tokens]
    if oversized:
        print(f"[FAIL] {len(oversized)} chunks exceed the budget, e.g. {oversized[:3]}")
        return 1

    # --- embed ---
    embedder = Embedder(settings.embed_model, settings.hf_home)
    started = time.perf_counter()
    vectors = embedder.embed_documents([c.text for c in chunks])
    embed_s = time.perf_counter() - started

    # --- persist chunks ---
    PROCESSED.mkdir(parents=True, exist_ok=True)
    chunks_path = PROCESSED / f"chunks_{cfg.chunk_size_tokens}_{cfg.chunk_overlap_tokens}.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(
                json.dumps(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "token_count": chunk.token_count,
                        "text": chunk.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # --- upsert ---
    collection = cfg.collection(settings.qdrant_collection_prefix)
    stored: int | None = None
    if args.no_upsert:
        print("[skip] --no-upsert: vectors built in memory, nothing written to Qdrant")
    else:
        try:
            client = indexer.connect(settings.qdrant_url)
            indexer.ensure_collection(client, collection, embedder.dim)
            written = indexer.upsert_chunks(client, collection, chunks, vectors)
            stored = client.count(collection_name=collection, exact=True).count
        except Exception as exc:
            print(f"[FAIL] Qdrant at {settings.qdrant_url}: {type(exc).__name__}: {exc}")
            print("       is the container up?  docker compose up -d qdrant")
            print(f"       chunks were still written to {chunks_path}")
            return 1
        if stored != written:
            print(f"[FAIL] upserted {written} points but collection reports {stored}")
            return 1

    # --- manifest: enough to reproduce this index, and to spot when it changes ---
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": [{"name": p.name, "bytes": p.stat().st_size} for p in pdfs],
        "pages": len(pages),
        "collection": None if args.no_upsert else collection,
        "chunk_size_tokens": cfg.chunk_size_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "chunks": len(chunks),
        "embed_model": settings.embed_model,
        "embed_dim": embedder.dim,
    }
    (PROCESSED / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tokens = [c.token_count for c in chunks]
    print()
    print(f"  pages        {len(pages)}")
    print(f"  chunks       {len(chunks)}")
    print(f"  tokens/chunk min {min(tokens)}  median {int(statistics.median(tokens))}  max {max(tokens)}")
    print(f"  vector dim   {embedder.dim}")
    print(f"  load {load_s:.2f}s  chunk {chunk_s:.2f}s  embed {embed_s:.2f}s")
    print(f"  chunks file  {chunks_path}")
    if stored is not None:
        print(f"  collection   {collection}: {stored} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
