"""The prompt contract.

Three jobs, each independently testable:

1. **Grounding** -- answer only from the numbered passages below.
2. **Citation** -- every factual sentence ends with the `[n]` of the passage supporting it.
   Numbering here matches the order of the retrieved chunks, so `[2]` in the answer maps
   directly to ``contexts[1]`` with no second model call to resolve references.
3. **Abstention** -- if the passages do not contain the answer, emit exactly
   ``INSUFFICIENT_CONTEXT``. A string sentinel rather than a polite sentence, because the
   parser can then set ``answerable=false`` deterministically instead of guessing from prose.

Temperature is pinned to 0 at the client: this is an extraction task, not a creative one.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.types import ScoredChunk

INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = """You answer questions about a single technical paper using only the context passages provided.

Rules:
1. Use only the numbered passages. Do not use outside knowledge, even if you are confident.
2. Every factual sentence must end with the marker(s) of the passage(s) that support it, e.g. "Scaled dot-product attention divides by sqrt(d_k) [2]."
3. Only use markers that appear in the passage list. Never cite a number that is not listed.
4. If the passages do not contain the answer, reply with exactly INSUFFICIENT_CONTEXT and nothing else.
5. Be concise: answer in at most four sentences, no preamble."""


def format_passages(chunks: Sequence[ScoredChunk]) -> str:
    blocks = []
    for marker, chunk in enumerate(chunks, start=1):
        text = " ".join(chunk.text.split())
        blocks.append(f"[{marker}] (page {chunk.page}) {text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[ScoredChunk]) -> str:
    return (
        f"Question: {question.strip()}\n\n"
        f"Context passages:\n\n{format_passages(chunks)}\n\n"
        "Answer using only the passages above, with [n] markers after each factual sentence."
    )
