"""Validate the hand-built test set.

    python -m scripts.build_testset

The set was authored by reading the extracted pages (facts verified, page numbers taken from
the chunks themselves). This script is the guard rail: it checks the file is well formed, that
ids are unique, that every answerable question cites at least one page inside the PDF, and that
the unanswerable traps are present -- a test set that silently loses its traps rewards a system
that answers everything.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

TESTSET = Path("evaluation/testset.jsonl")
TYPES = {"numeric", "definition", "why", "multi_hop", "unanswerable"}
MAX_PAGE = 15


def main() -> int:
    if not TESTSET.exists():
        print(f"[FAIL] {TESTSET} not found")
        return 1

    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems: list[str] = []

    seen: set[str] = set()
    for row in rows:
        missing = {"id", "question", "reference", "source_pages", "type"} - row.keys()
        if missing:
            problems.append(f"{row.get('id', '?')}: missing fields {sorted(missing)}")
            continue
        if row["id"] in seen:
            problems.append(f"{row['id']}: duplicate id")
        seen.add(row["id"])
        if row["type"] not in TYPES:
            problems.append(f"{row['id']}: unknown type {row['type']!r}")
        if row["type"] == "unanswerable":
            if row["source_pages"]:
                problems.append(f"{row['id']}: unanswerable item must not cite pages")
        else:
            if not row["source_pages"]:
                problems.append(f"{row['id']}: answerable item needs source_pages")
            bad = [p for p in row["source_pages"] if not 1 <= p <= MAX_PAGE]
            if bad:
                problems.append(f"{row['id']}: pages outside 1..{MAX_PAGE}: {bad}")
        if len(row["question"]) < 10:
            problems.append(f"{row['id']}: question too short to be meaningful")

    counts = Counter(row["type"] for row in rows)
    answerable = sum(count for kind, count in counts.items() if kind != "unanswerable")

    print(f"  items      {len(rows)}  ({answerable} answerable, {counts['unanswerable']} traps)")
    print(f"  types      {dict(counts)}")
    print(f"  pages used {sorted({p for row in rows for p in row['source_pages']})}")

    if len(rows) < 30:
        problems.append(f"only {len(rows)} items; the brief asks for 30+")
    if counts["unanswerable"] < 3:
        problems.append("keep at least 3 unanswerable traps")

    if problems:
        print("\n[FAIL] problems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("\n[ok]   test set is valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
