"""Chunker invariants. Uses a fake tokenizer, so no model download and no network in CI."""

from __future__ import annotations

from app.config import RetrievalConfig
from app.ingestion.chunker import chunk_page, chunk_pages
from app.ingestion.loader import Page


class WordTokenizer:
    """Deterministic stand-in: one token per whitespace-separated word."""

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._to_word: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self._to_id:
                token_id = len(self._to_id) + 1
                self._to_id[word] = token_id
                self._to_word[token_id] = word
            ids.append(self._to_id[word])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._to_word.get(i, "?") for i in token_ids)


def make_page(text: str, page: int = 1, doc_id: str = "doc") -> Page:
    return Page(doc_id=doc_id, page=page, text=text)


def sentences(n: int, words: int = 5) -> str:
    return " ".join(
        f"sentence{i} " + " ".join(f"w{i}_{k}" for k in range(words)) + "." for i in range(n)
    )


def test_every_chunk_respects_the_token_budget() -> None:
    cfg = RetrievalConfig(name="test", chunk_size_tokens=20, chunk_overlap_tokens=5)
    chunks = chunk_page(make_page(sentences(40)), cfg, WordTokenizer())

    assert len(chunks) > 1
    assert all(c.token_count <= cfg.chunk_size_tokens for c in chunks)


def test_overlap_carries_the_previous_tail() -> None:
    cfg = RetrievalConfig(name="test", chunk_size_tokens=30, chunk_overlap_tokens=10)
    chunks = chunk_page(make_page(sentences(30)), cfg, WordTokenizer())

    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert set(earlier.text.split()) & set(later.text.split()), "no overlap between chunks"


def test_oversized_single_sentence_is_hard_split() -> None:
    one_long_sentence = " ".join(f"token{i}" for i in range(200)) + "."
    cfg = RetrievalConfig(name="test", chunk_size_tokens=20, chunk_overlap_tokens=4)
    chunks = chunk_page(make_page(one_long_sentence), cfg, WordTokenizer())

    assert len(chunks) >= 10
    assert all(c.token_count <= cfg.chunk_size_tokens for c in chunks)
    # hard-split pieces cannot report honest character offsets
    assert all(c.char_start is None for c in chunks)


def test_chunks_never_cross_page_boundaries() -> None:
    cfg = RetrievalConfig(name="test", chunk_size_tokens=12, chunk_overlap_tokens=3)
    pages = [make_page(sentences(20), page=1), make_page(sentences(20), page=2)]
    chunks = chunk_pages(pages, cfg, WordTokenizer())

    assert {c.page for c in chunks} == {1, 2}
    for chunk in chunks:
        source = next(p.text for p in pages if p.page == chunk.page)
        # every token in the chunk must exist on its own page
        assert set(chunk.text.split()) <= set(source.split())


def test_chunk_ids_are_deterministic_and_ordered() -> None:
    cfg = RetrievalConfig(name="test", chunk_size_tokens=15, chunk_overlap_tokens=3)
    first = chunk_page(make_page(sentences(12)), cfg, WordTokenizer())
    second = chunk_page(make_page(sentences(12)), cfg, WordTokenizer())

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert first[0].chunk_id == "doc:p01:c000"


def test_extreme_overlap_still_terminates() -> None:
    cfg = RetrievalConfig(name="test", chunk_size_tokens=25, chunk_overlap_tokens=24)
    chunks = chunk_page(make_page(sentences(60)), cfg, WordTokenizer())

    assert 1 < len(chunks) <= 61
    assert all(c.token_count <= cfg.chunk_size_tokens for c in chunks)
