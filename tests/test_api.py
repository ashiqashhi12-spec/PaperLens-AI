"""API contract tests. No models, no Qdrant: fake services are injected into app.state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.core.errors import IndexNotReady
from app.dependencies import get_services
from app.main import create_app
from app.pipeline import NO_ANSWER, AskResult
from app.retrieval.types import ScoredChunk


def chunk(chunk_id: str = "doc:p04:c001", page: int = 4) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        doc_id="doc",
        page=page,
        text="Scaled dot-product attention divides by sqrt(d_k) [2].",
        score=0.87,
        rank=1,
        source="rerank",
    )


def result(**overrides) -> AskResult:
    base = dict(
        question="Why divide by sqrt(d_k)?",
        answer="Because dot products grow with d_k [1].",
        answerable=True,
        contexts=(chunk(),),
        markers=(1,),
        timings_ms={"retrieve": 12.5, "generate": 340.1},
        prompt_tokens=800,
        completion_tokens=40,
        cost_usd=0.00034,
        model="gemini-2.5-flash",
        config="hybrid_rerank",
    )
    base.update(overrides)
    return AskResult(**base)


class FakePipeline:
    def __init__(self, ask_result: AskResult) -> None:
        self._result = ask_result
        self.model = ask_result.model
        self.calls: list[tuple[str, int | None]] = []

    def answer(self, question: str, top_n: int | None = None) -> AskResult:
        self.calls.append((question, top_n))
        return self._result


class FakeServices:
    def __init__(self, ask_result: AskResult, status: str = "ok") -> None:
        self.pipeline = FakePipeline(ask_result)
        self._status = status

    def health(self) -> dict:
        return {
            "status": self._status,
            "collection": "attn_500_50",
            "points": 27,
            "bm25_chunks": 27,
            "llm_provider": "gemini",
            "llm_model": "gemini-2.5-flash",
            "version": "0.1.0",
        }


def client(services: FakeServices) -> TestClient:
    return TestClient(create_app(services=services))


def test_health_reports_ready() -> None:
    with client(FakeServices(result())) as http:
        response = http.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["points"] == 27


def test_health_reports_not_ready_with_503() -> None:
    with client(FakeServices(result(), status="not_ready")) as http:
        response = http.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_ask_returns_answer_citations_and_telemetry() -> None:
    services = FakeServices(result())
    with client(services) as http:
        response = http.post("/ask", json={"question": "Why divide by sqrt(d_k)?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answerable"] is True
    assert body["citations"][0]["marker"] == 1
    assert body["citations"][0]["page"] == 4
    assert body["usage"]["prompt_tokens"] == 800
    assert body["timings_ms"]["generate"] == pytest.approx(340.1)
    assert services.pipeline.calls == [("Why divide by sqrt(d_k)?", None)]


def test_ask_rejects_too_short_question_with_error_envelope() -> None:
    with client(FakeServices(result())) as http:
        response = http.post("/ask", json={"question": "hi"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_ask_abstention_is_visible_not_hidden_in_prose() -> None:
    abstained = result(answer=NO_ANSWER, answerable=False, markers=(), contexts=())
    with client(FakeServices(abstained)) as http:
        body = http.post("/ask", json={"question": "What is the capital of France?"}).json()

    assert body["answerable"] is False
    assert body["citations"] == []
    assert body["contexts"] == []


def test_missing_services_maps_to_503_index_not_ready() -> None:
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=None, startup_error="chunks.jsonl missing"))
    )

    with pytest.raises(IndexNotReady) as excinfo:
        get_services(request)

    assert excinfo.value.status_code == 503
    assert "chunks.jsonl missing" in (excinfo.value.hint or "")

def test_upload_rejects_non_pdf_file() -> None:
    with client(FakeServices(result())) as http:
        response = http.post(
            "/upload",
            files={"file": ("sample.txt", b"not a pdf", "text/plain")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Please upload a PDF file"


def test_upload_returns_503_when_services_are_unavailable() -> None:
    app = create_app(services=FakeServices(result()))

    with TestClient(app) as http:
        app.state.services = None

        response = http.post(
            "/upload",
            files={
                "file": (
                    "sample.pdf",
                    b"fake pdf",
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG services are not ready"


def test_upload_rejects_empty_pdf() -> None:
    with client(FakeServices(result())) as http:
        response = http.post(
            "/upload",
            files={"file": ("sample.pdf", b"", "application/pdf")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded PDF is empty"


def test_upload_rejects_oversized_pdf() -> None:
    oversized_content = b"x" * (main_module.MAX_UPLOAD_SIZE + 1)

    with client(FakeServices(result())) as http:
        response = http.post(
            "/upload",
            files={
                "file": (
                    "sample.pdf",
                    oversized_content,
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "PDF file size exceeds the 10 MB limit."
    )


def test_documents_returns_saved_documents(monkeypatch) -> None:
    documents = [
        {
            "document_id": "doc-123",
            "filename": "sample.pdf",
            "pages": 5,
            "chunks": 10,
            "collection": "paper_doc123",
        }
    ]

    monkeypatch.setattr(
        main_module,
        "get_all_documents",
        lambda: documents,
    )

    with client(FakeServices(result())) as http:
        response = http.get("/documents")

    assert response.status_code == 200
    assert response.json() == documents
