"""Inspect which questions lose relevant pages at shorter CrossEncoder lengths."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results" / "reranker_length_benchmark.json"
TOP_N = 5


def main():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    results = payload["results"]

    baseline = results["512"]["items"]
    by_id = {
        length: {row["id"]: row for row in results[length]["items"]}
        for length in ("512", "256", "128")
    }

    losses = []
    for base_row in baseline:
        relevant = set(base_row.get("source_pages", []))
        if not relevant:
            continue

        row_512 = by_id["512"][base_row["id"]]
        row_256 = by_id["256"][base_row["id"]]
        row_128 = by_id["128"][base_row["id"]]

        hits_512 = relevant.intersection(row_512["retrieved_pages"][:TOP_N])
        hits_256 = relevant.intersection(row_256["retrieved_pages"][:TOP_N])
        hits_128 = relevant.intersection(row_128["retrieved_pages"][:TOP_N])

        # Highlight questions where a shorter length loses at least one relevant page
        # that was present in the 512-token top five.
        lost_256 = hits_512 - hits_256
        lost_128 = hits_512 - hits_128
        if lost_256 or lost_128:
            losses.append((base_row, lost_256, lost_128, hits_512, hits_256, hits_128))

    print(f"Questions with a relevance loss vs 512: {len(losses)}")
    print("=" * 88)
    for row, lost_256, lost_128, hits_512, hits_256, hits_128 in losses:
        print(f'\nID: {row["id"]}')
        print(f'Question: {row["question"]}')
        print(f'Relevant source pages: {row.get("source_pages", [])}')
        print(f'512 retrieved pages: {by_id["512"][row["id"]]["retrieved_pages"]}')
        print(f'256 retrieved pages: {by_id["256"][row["id"]]["retrieved_pages"]}')
        print(f'128 retrieved pages: {by_id["128"][row["id"]]["retrieved_pages"]}')
        print(f'Relevant pages found (512 / 256 / 128): {sorted(hits_512)} / {sorted(hits_256)} / {sorted(hits_128)}')
        if lost_256:
            print(f'Pages lost at 256: {sorted(lost_256)}')
        if lost_128:
            print(f'Pages lost at 128: {sorted(lost_128)}')
        print("-" * 88)


if __name__ == "__main__":
    main()
