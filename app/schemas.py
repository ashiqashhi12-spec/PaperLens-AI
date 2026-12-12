
"""API contract (Pydantic v2)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,
        examples=["Why sqrt(d_k)?"],
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Override final number of chunks (debugging)",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional document ID. If omitted, use general AI chat.",
    )
    session_id: str | None = Field(
        default=None,
        description="Conversation session ID for chat memory",
    )


class Citation(BaseModel):
    marker: int = Field(description="The [n] the answer used")
    chunk_id: str
    page: int
    text: str = Field(description="Passage text, truncated for the response")


class ContextOut(BaseModel):
    chunk_id: str
    page: int
    score: float
    source: str
    token_count: int | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float = Field(
        description="Shadow cost at list price; the free tier bills $0"
    )
    model: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation]
    contexts: list[ContextOut]
    timings_ms: dict[str, float]
    usage: Usage
    config: str
    session_id: str | None = Field(
        default=None,
        description="Conversation session ID to use for follow-up questions",
    )


class HealthResponse(BaseModel):
    status: str = Field(description="ok | degraded | not_ready")
    collection: str
    points: int
    bm25_chunks: int
    llm_provider: str
    llm_model: str
    version: str


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    collection: str
    message: str
