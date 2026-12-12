"""Domain exceptions and their HTTP mapping.

The API returns `{"error": {"code", "message", "hint"}}` with a code a client can branch on.
Distinguishing 429 from 502 matters: 429 means "wait, the free tier is throttling you" and is
retryable by the client, 502 means "we broke" and is not.
"""

from __future__ import annotations


class RagError(Exception):
    code = "rag_error"
    status_code = 500

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict:
        payload = {"code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        return payload


class IndexNotReady(RagError):
    """Collection missing/empty, or chunks.jsonl not built yet."""

    code = "index_not_ready"
    status_code = 503


class RetrievalError(RagError):
    """Qdrant unreachable or the query failed."""

    code = "retrieval_failed"
    status_code = 502


class GenerationError(RagError):
    """The LLM returned nothing usable."""

    code = "generation_failed"
    status_code = 502


class LLMQuotaError(RagError):
    """Free-tier rate limit. Surfaced, never silently retried against another model."""

    code = "llm_quota_exceeded"
    status_code = 429


class InvalidRequest(RagError):
    """Semantic validation the Pydantic schema cannot express."""

    code = "invalid_request"
    status_code = 422
