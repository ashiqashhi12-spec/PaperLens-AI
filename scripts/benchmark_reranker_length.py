"""Benchmark CrossEncoder sequence lengths (512/256/128) for Paper RAG.

Runs retrieval-only evaluation: no LLM or RAGAS calls. Candidate sets are created once
using the project's dense + BM25 + RRF stack, then reused for every sequence length.
Results are written to a new JSON file, leaving existing evaluation results untouched.
"""
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.config import configure_hf_cache, get_settings
from app.dependencies import build_services
from app.retrieval.hybrid import reciprocal_rank_fusion
from evaluation.configs import HYBRID

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "evaluation" / "testset.jsonl"
OUTPUT = ROOT / "evaluation" / "results" / "reranker_length_benchmark.json"
LENGTHS = (512, 256, 128)
TOP_N = 5


def read_testset():
    with TESTSET.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def metrics(rows):
    scored = [r for r in rows if r["source_pages"]]
    if not scored:
        return {"items": 0, "recall_at_5": None, "mrr": None, "avg_latency_ms": None}
    recalls, reciprocal_ranks = [], []
    for row in scored:
        relevant = set(row["source_pages"])
        pages = row["retrieved_pages"][:TOP_N]
        recalls.append(len(relevant.intersection(pages)) / len(relevant))
        rr = 0.0
        for rank, page in enumerate(pages, start=1):
            if page in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    latencies = [r["latency_ms"] for r in rows]
    return {
        "items": len(scored),
        "recall_at_5": statistics.mean(recalls),
        "mrr": statistics.mean(reciprocal_ranks),
        "avg_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
    }


def main():
    questions = read_testset()
    settings = get_settings()

    # HYBRID config has the same 500/50 chunks and 20 candidate width as HYBRID_RERANK,
    # but build_services won't load its CrossEncoder. We manually fuse 20 candidates.
    services = build_services(settings=settings, config=HYBRID, with_llm=False)
    cfg = services.config
    candidate_sets = []
    for item in questions:
        q = item["question"]
        width = cfg.candidate_top_k
        dense_hits = services.pipeline.dense.search(q, width)
        bm25_hits = services.pipeline.bm25.search(q, width)
        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=cfg.rrf_k,
            limit=width,
        )
        candidate_sets.append((item, fused))

    cache = configure_hf_cache(settings.hf_home)
    model = CrossEncoder(
        settings.rerank_model,
        device="cpu",
        cache_folder=str(cache),
        max_length=512,
    )

    results_by_length = {}
    baseline_top_ids = {}

    for length in LENGTHS:
        # CrossEncoder tokenizes using this max_length property; the model weights remain the same.
        model.max_length = length

        # Warm up once at each length; don't include first-run startup in the latency measurement.
        if candidate_sets:
            warm_item, warm_candidates = candidate_sets[0]
            warm_pairs = [(warm_item["question"], c.text) for c in warm_candidates]
            model.predict(warm_pairs, batch_size=16, show_progress_bar=False)

        rows = []
        for item, candidates in candidate_sets:
            pairs = [(item["question"], c.text) for c in candidates]
            start = time.perf_counter()
            scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
            latency_ms = (time.perf_counter() - start) * 1000

            order = sorted(
                range(len(candidates)),
                key=lambda i: (-float(scores[i]), candidates[i].chunk_id),
            )[:TOP_N]
            top_chunks = [candidates[i] for i in order]
            top_ids = [c.chunk_id for c in top_chunks]
            pages = [c.page for c in top_chunks]

            if length == 512:
                baseline_top_ids[item["id"]] = set(top_ids)
                overlap = 1.0
            else:
                baseline = baseline_top_ids[item["id"]]
                overlap = len(baseline.intersection(top_ids)) / TOP_N

            rows.append({
                "id": item["id"],
                "question": item["question"],
                "source_pages": item.get("source_pages", []),
                "retrieved_pages": pages,
                "top_chunk_ids": top_ids,
                "top5_overlap_vs_512": overlap,
                "latency_ms": latency_ms,
            })

        summary = metrics(rows)
        summary["avg_top5_overlap_vs_512"] = statistics.mean(
            r["top5_overlap_vs_512"] for r in rows
        ) if rows else None
        results_by_length[str(length)] = {"summary": summary, "items": rows}
        print(
            f"max_length={length}: Recall@5={summary['recall_at_5']:.4f}, "
            f"MRR={summary['mrr']:.4f}, avg latency={summary['avg_latency_ms']:.1f} ms, "
            f"top-5 overlap={summary['avg_top5_overlap_vs_512']:.1%}"
        )

    payload = {
        "experiment": "CrossEncoder max_length benchmark",
        "model": settings.rerank_model,
        "device": "cpu",
        "candidate_top_k": cfg.candidate_top_k,
        "final_top_n": TOP_N,
        "testset": str(TESTSET.relative_to(ROOT)),
        "lengths": list(LENGTHS),
        "results": results_by_length,
        "note": "Page-level relevance metrics; latency is reranker predict time only. "
                "Candidate retrieval was computed once and reused for all lengths.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to: {OUTPUT}")

    del model
    gc.collect()


if __name__ == "__main__":
    main()
