"""Lexical retrieval with BM25.

Why this exists next to embeddings: dense vectors are weak on exact tokens -- "d_k", "8 heads",
"BLEU 28.4", "WMT 2014", "P100". Those are exactly the strings a reader asks about in a
technical paper, and BM25 hits them with no model and no training.

The index is rebuilt from `data/processed/chunks_*.jsonl` at startup (~0.2 s for 27 chunks)
rather than pickled to disk. Derived state that can be rebuilt cheaply should be rebuilt: a
stale pickle is a class of bug that only shows up as "retrieval silently used yesterday's
chunks".

Tokenisation is a regex plus a small stopword list, not NLTK: one less download, deterministic,
and adequate at this corpus size.

Known weakness, stated rather than hidden: BM25 has no synonymy -- it cannot connect "how many
attention heads" to "h = 8" unless the words match. That is precisely the gap hybrid retrieval
fills.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.retrieval.types import ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those", "of", "to", "in", "for", "on", "with", "without", "at", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their", "his", "her", "they", "we", "you", "i", "he", "she", "not", "no", "nor", "do", "does", "did", "done", "can", "could", "should", "would", "may", "might", "must", "will", "shall", "about", "into", "over", "under", "such", "which", "who", "whom", "what", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some"]
)


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]


class BM25Retriever:
    def __init__(self, rows: Sequence[dict]) -> None:
        if not rows:
            raise ValueError("BM25 needs at least one chunk; is the index built?")
        self._rows = list(rows)
        self._by_id = {row["chunk_id"]: row for row in self._rows}
        self._bm25 = BM25Okapi([tokenize(row["text"]) for row in self._rows])

    @classmethod
    def from_jsonl(cls, path: str | Path) -> BM25Retriever:
        rows = [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def search(self, query: str, k: int = 20) -> list[ScoredChunk]:
        scores = self._bm25.get_scores(tokenize(query))
        # sort by score desc, then chunk_id for a deterministic tie-break
        order = sorted(
            range(len(self._rows)),
            key=lambda i: (-float(scores[i]), self._rows[i]["chunk_id"]),
        )[:k]

        hits: list[ScoredChunk] = []
        for rank, index in enumerate(order, start=1):
            row = self._rows[index]
            hits.append(
                ScoredChunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    page=int(row["page"]),
                    text=row["text"],
                    score=float(scores[index]),
                    rank=rank,
                    source="bm25",
                )
            )
        return hits
