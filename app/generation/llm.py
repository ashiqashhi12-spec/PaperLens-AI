"""LLM providers behind one protocol: `complete(system, user) -> LLMResult`.

GeminiClient  -- google-genai SDK, free tier. Returns real token usage from the response
                 metadata, so cost accounting is measured rather than estimated. A 429 becomes
                 LLMQuotaError with a hint; it never silently falls back to another model.
OllamaClient  -- local llama3.2:3b. No key, no network, works offline. Slower and weaker, but
                 the provider is a config value, not a rewrite.

Both return the same `LLMResult`, so the pipeline cannot tell them apart and the evaluation
can treat "free API" vs "local" as an explicit variable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.config import Settings
from app.core.errors import GenerationError, LLMQuotaError


@dataclass(frozen=True, slots=True)
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> LLMResult: ...


def _looks_like_quota_error(message: str) -> bool:
    raised = message.upper()
    return "429" in raised or "RESOURCE_EXHAUSTED" in raised or "QUOTA" in raised


class GeminiClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise GenerationError(
                "GEMINI_API_KEY is not set",
                hint="paste a free key from https://aistudio.google.com/apikey into .env, "
                "or set LLM_PROVIDER=ollama to stay local",
            )
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str) -> LLMResult:
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=user,
                config=self._types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0.0,
                    max_output_tokens=768,
                ),
            )
        except Exception as exc:  # SDK exception types vary by version
            if _looks_like_quota_error(str(exc)):
                raise LLMQuotaError(
                    "Gemini free-tier rate limit hit",
                    hint="wait for the quota window to reset, or switch LLM_PROVIDER=ollama",
                ) from exc
            raise GenerationError(f"Gemini call failed: {exc}") from exc

        try:
            text = (response.text or "").strip()
        except Exception as exc:  # response.text raises when the candidate is blocked
            raise GenerationError(f"Gemini returned no usable text: {exc}") from exc

        usage = getattr(response, "usage_metadata", None)
        return LLMResult(
            text=text,
            prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            completion_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            model=self.model,
        )


class OllamaClient:
    def __init__(self, host: str, model: str) -> None:
        import ollama

        self._ollama = ollama
        self._client = ollama.Client(host=host)
        self.model = model

    def complete(self, system: str, user: str) -> LLMResult:
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": 0.0, "num_predict": 768},
            )
        except Exception as exc:
            raise GenerationError(
                f"Ollama call failed: {exc}",
                hint="is the server running?  ollama serve  (and: ollama list)",
            ) from exc

        message = getattr(response, "message", None)
        text = (getattr(message, "content", "") or "").strip()
        return LLMResult(
            text=text,
            prompt_tokens=int(getattr(response, "prompt_eval_count", 0) or 0),
            completion_tokens=int(getattr(response, "eval_count", 0) or 0),
            model=self.model,
        )


def make_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "gemini":
        return GeminiClient(settings.gemini_api_key, settings.gemini_model)
    return OllamaClient(settings.ollama_host, settings.ollama_model)
