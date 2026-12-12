from types import SimpleNamespace

from app.main import _to_response
from app.pipeline import AskResult


def test_to_response_formats_citations_and_contexts():
    context = SimpleNamespace(
        chunk_id="chunk-1",
        page=2,
        text="   This   is   sample   PDF text.   ",
        score=0.876543,
        source="sample.pdf",
    )

    result = AskResult(
        question="What is the sample question?",
        answer="This is the answer.",
        answerable=True,
        contexts=[context],
        markers=[1],
        timings_ms={"retrieval": 10},
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.123456789,
        model="test-model",
        config="top_n=5",
    )

    response = _to_response(result)

    assert response.answer == "This is the answer."
    assert response.answerable is True

    assert len(response.citations) == 1
    assert response.citations[0].marker == 1
    assert response.citations[0].chunk_id == "chunk-1"
    assert response.citations[0].page == 2
    assert response.citations[0].text == "This is sample PDF text."

    assert response.contexts[0].score == 0.8765
    assert response.contexts[0].source == "sample.pdf"

    assert response.usage.prompt_tokens == 100
    assert response.usage.completion_tokens == 50
    assert response.usage.cost_usd == 0.12345679
    assert response.usage.model == "test-model"