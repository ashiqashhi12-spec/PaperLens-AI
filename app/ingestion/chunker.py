"""Token-aware, sentence-aligned chunking.

Why token-based: the encoder truncates at 512 tokens. A 2000-character chunk can measure 600
tokens on dense technical prose, so its tail would never be embedded -- the text we store and
the text the model saw would diverge, silently. Counting with the embedding model's own
tokenizer removes that failure mode, and is why `CHUNK_SIZE_TOKENS` is capped at 512 in config.

Design rules:
  * cut on sentence boundaries where possible, never mid-token
  * a single sentence longer than the window is hard-split by tokens (equations do this)
  * `overlap` tokens are repeated from the previous chunk's tail, so a fact straddling a
    boundary is still retrievable from one side
  * chunks never cross a page boundary -- a citation must resolve to one page
  * chunk_id is deterministic (`doc:p03:c007`), so re-ingesting is idempotent
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.config import RetrievalConfig
from app.ingestion.loader import Page


class Tokenizer(Protocol):
    """Just the two methods we use, so tests can pass a fake and never download a model."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    chunk_index: int
    text: str
    token_count: int
    # None only for hard-split pieces of an oversized sentence, where token offsets cannot be
    # mapped back to character offsets honestly
    char_start: int | None = None
    char_end: int | None = None


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [s for s in spans if text[s[0]:s[1]].strip()]


def _count(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _hard_split(text: str, cfg: RetrievalConfig, tokenizer: Tokenizer) -> list[str]:
    """Token-window split for any single sentence that exceeds the chunk budget."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    step = max(1, cfg.chunk_size_tokens - cfg.chunk_overlap_tokens)
    pieces: list[str] = []
    for offset in range(0, len(ids), step):
        window = ids[offset: offset + cfg.chunk_size_tokens]
        if not window:
            break
        pieces.append(tokenizer.decode(window).strip())
        if offset + cfg.chunk_size_tokens >= len(ids):
            break
    return [p for p in pieces if p]


def _emit(
    page: Page,
    index: int,
    text: str,
    tokenizer: Tokenizer,
    start: int | None,
    end: int | None,
) -> Chunk:
    return Chunk(
        chunk_id=f"{page.doc_id}:p{page.page:02d}:c{index:03d}",
        doc_id=page.doc_id,
        page=page.page,
        chunk_index=index,
        text=text,
        token_count=_count(tokenizer, text),
        char_start=start,
        char_end=end,
    )


def chunk_page(page: Page, cfg: RetrievalConfig, tokenizer: Tokenizer) -> list[Chunk]:
    spans = _sentence_spans(page.text)
    if not spans:
        return []
    tokens = [_count(tokenizer, page.text[a:b].strip()) for a, b in spans]

    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        # a single oversized sentence (an equation, a table row): split it by tokens
        if tokens[i] > cfg.chunk_size_tokens:
            for piece in _hard_split(page.text[spans[i][0]:spans[i][1]], cfg, tokenizer):
                chunks.append(_emit(page, len(chunks), piece, tokenizer, None, None))
            i += 1
            continue

        total = 0
        j = i
        while j < len(spans) and total + tokens[j] <= cfg.chunk_size_tokens:
            total += tokens[j]
            j += 1

        start, end = spans[i][0], spans[j - 1][1]
        text = page.text[start:end].strip()

        # whitespace between sentences can add a token or two; hard-split rather than overshoot
        if _count(tokenizer, text) > cfg.chunk_size_tokens:
            for piece in _hard_split(text, cfg, tokenizer):
                chunks.append(_emit(page, len(chunks), piece, tokenizer, None, None))
        else:
            chunks.append(_emit(page, len(chunks), text, tokenizer, start, end))

        if j >= len(spans):
            break

        # carry the tail of this chunk into the next one, up to `overlap` tokens
        k, overlap = j, 0
        while k - 1 > i and overlap + tokens[k - 1] <= cfg.chunk_overlap_tokens:
            k -= 1
            overlap += tokens[k]
        i = k

    return chunks


def chunk_pages(pages: Sequence[Page], cfg: RetrievalConfig, tokenizer: Tokenizer) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        out.extend(chunk_page(page, cfg, tokenizer))
    return out
