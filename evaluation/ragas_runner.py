"""RAGAS harness (ragas 0.4.x).

    faithfulness        every claim in the answer is supported by the retrieved contexts
    answer_relevancy    the answer addresses the question (LLM + embeddings)
    context_precision   retrieved chunks that are actually relevant, ranked well
    context_recall      the contexts contain what the reference answer needs

Judge choice is explicit: the judge is a Gemini model but configured separately
(`JUDGE_MODEL`), because using the *generation* model as its own judge is self-preference bias.
The judge is pinned in the report so two runs are comparable. Local Ollama is available as a
second opinion on a small sample when quota is tight.

Embeddings for `answer_relevancy` come from the project's own `Embedder` adapter rather than
RAGAS's default, for two reasons: it reuses the model already cached in `.cache/hf`, and the
judge then measures similarity in the same vector space the retriever uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from app.config import Settings
from app.core.errors import GenerationError
from app.ingestion.embedder import Embedder


@dataclass(frozen=True, slots=True)
class Sample:
    question: str
    answer: str
    contexts: list[str]
    reference: str


def build_embeddings(settings: Settings):
    from ragas.embeddings import base as ragas_embeddings

    class ProjectEmbeddings(ragas_embeddings.BaseRagasEmbedding):
        """Adapter so RAGAS uses the same bge-small as retrieval."""

        def __init__(self, embedder: Embedder) -> None:
            self._embedder = embedder

        def embed_text(self, text: str, **kwargs) -> list[float]:
            # no query instruction: this compares two questions symmetrically
            return self._embedder.embed_documents([text])[0].tolist()

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return self.embed_text(text)

    return ProjectEmbeddings(Embedder(settings.embed_model, settings.hf_home))


def build_judge(settings: Settings):
    if not settings.gemini_api_key:
        raise GenerationError(
            "RAGAS needs a judge LLM and GEMINI_API_KEY is empty",
            hint="paste a free key into .env, or run with --no-ragas for retrieval-only metrics",
        )
    from google import genai
    from ragas.llms import llm_factory

    client = genai.Client(api_key=settings.gemini_api_key)
    return llm_factory(settings.judge_model, provider="google", client=client)


def build_metrics(judge, embeddings) -> list:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    return [
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=embeddings),
        ContextPrecision(llm=judge),
        ContextRecall(llm=judge),
    ]


def score(samples: list[Sample], settings: Settings) -> dict[str, float]:
    """Run RAGAS over the samples and return one mean per metric."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate

    if not samples:
        return {}

    judge = build_judge(settings)
    embeddings = build_embeddings(settings)
    metrics = build_metrics(judge, embeddings)

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=sample.question,
                retrieved_contexts=sample.contexts,
                response=sample.answer,
                reference=sample.reference,
            )
            for sample in samples
        ]
    )

    result = evaluate(
        dataset,
        metrics=metrics,
        llm=judge,
        embeddings=embeddings,
        show_progress=True,
    )
    frame = result.to_pandas()

    scores: dict[str, float] = {}
    for metric in metrics:
        column = getattr(metric, "name", None)
        if column and column in frame.columns:
            values = [v for v in frame[column].tolist() if v == v]  # drop NaN
            if values:
                scores[column] = float(mean(values))
    return scores
