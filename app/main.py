
"""FastAPI entrypoint.

    uvicorn app.main:app --reload --port 8000

Routes stay thin: validate, call the pipeline in a worker thread, map domain errors to status
codes. The pipeline is CPU-bound (torch), so it must not run on the event loop -- run_in_threadpool
keeps /health responsive while an answer is being generated.

Startup failure is handled gracefully: if the index or Qdrant is missing, the app still starts
and /health reports not_ready with a hint, instead of crash-looping in a container.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import asdict

from collections import defaultdict
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app import __version__
from app.config import get_settings
from app.core.errors import RagError
from app.core.logging import configure_logging
from app.database import (
    get_all_documents,
    initialize_database,
    save_document,
)
from app.dependencies import Services, build_services, get_services
from app.ingestion.chunker import chunk_pages
from app.ingestion.loader import load_pdf
from app.ingestion import indexer
from app.pipeline import AskResult, RagPipeline
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    ContextOut,
    HealthResponse,
    UploadResponse,
    Usage,
)

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 400
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB


def _to_response(result: AskResult) -> AskResponse:
    by_marker = {
        index: chunk
        for index, chunk in enumerate(result.contexts, start=1)
    }

    citations = [
        Citation(
            marker=marker,
            chunk_id=by_marker[marker].chunk_id,
            page=by_marker[marker].page,
            text=" ".join(by_marker[marker].text.split())[:SNIPPET_CHARS],
        )
        for marker in result.markers
        if marker in by_marker
    ]

    return AskResponse(
        answer=result.answer,
        answerable=result.answerable,
        citations=citations,
        contexts=[
            ContextOut(
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                score=round(float(chunk.score), 4),
                source=chunk.source,
            )
            for chunk in result.contexts
        ],
        timings_ms=result.timings_ms,
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=round(result.cost_usd, 8),
            model=result.model,
        ),
        config=result.config,
    )


def _index_uploaded_pdf(
    pdf_path: Path,
    document_id: str,
    base: Services,
) -> Services:
    settings = base.settings
    config = base.config
    embedder = base.pipeline.dense.embedder
    store = base.store

    if store is None:
        raise RuntimeError("Qdrant is not connected")

    pages = load_pdf(pdf_path, doc_id=document_id)
    tokenizer = embedder.model.tokenizer

    chunks = chunk_pages(pages, config, tokenizer)

    if not chunks:
        raise ValueError("No chunks could be created from this PDF")

    vectors = embedder.embed_documents(
        [chunk.text for chunk in chunks]
    )

    collection = f"paper_{document_id}"

    indexer.ensure_collection(
        store,
        collection,
        embedder.dim,
        recreate=False,
    )

    indexer.upsert_chunks(
        store,
        collection,
        chunks,
        vectors,
    )

    rows = [asdict(chunk) for chunk in chunks]
    bm25 = BM25Retriever(rows)

    dense = DenseRetriever(
        store,
        collection,
        embedder,
    )

    pipeline = RagPipeline(
        config=config,
        dense=dense,
        bm25=bm25,
        llm=base.pipeline.llm,
        reranker=base.pipeline.reranker,
    )

    return Services(
        settings=settings,
        config=config,
        pipeline=pipeline,
        collection=collection,
        store=store,
        chunks=len(chunks),
    )


def _restore_document_services(
    document: dict,
    base: Services,
) -> Services:
    """Restore a document's retrieval pipeline without re-embedding."""

    document_id = document["document_id"]
    collection = document["collection"]
    pdf_path = Path(document["pdf_path"])

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Saved PDF not found: {pdf_path}"
        )

    store = base.store

    if store is None:
        raise RuntimeError("Qdrant is not connected")

    if not store.collection_exists(collection):
        raise RuntimeError(
            f"Qdrant collection not found: {collection}"
        )

    points = store.count(
        collection,
        exact=True,
    ).count

    if points == 0:
        raise RuntimeError(
            f"Qdrant collection is empty: {collection}"
        )

    # Recreate chunks from the original PDF.
    pages = load_pdf(
        pdf_path,
        doc_id=document_id,
    )

    tokenizer = base.pipeline.dense.embedder.model.tokenizer

    chunks = chunk_pages(
        pages,
        base.config,
        tokenizer,
    )

    if not chunks:
        raise ValueError(
            f"No chunks restored for document: {document_id}"
        )

    # Rebuild BM25 locally without generating embeddings.
    rows = [asdict(chunk) for chunk in chunks]
    bm25 = BM25Retriever(rows)

    # Reuse the existing Qdrant collection.
    dense = DenseRetriever(
        store,
        collection,
        base.pipeline.dense.embedder,
    )

    pipeline = RagPipeline(
        config=base.config,
        dense=dense,
        bm25=bm25,
        llm=base.pipeline.llm,
        reranker=base.pipeline.reranker,
    )

    return Services(
        settings=base.settings,
        config=base.config,
        pipeline=pipeline,
        collection=collection,
        store=store,
        chunks=len(chunks),
    )


MAX_HISTORY_PAIRS = 8


def _rewrite_follow_up(
    question: str,
    history: list[dict[str, str]],
    llm,
) -> str:
    """Rewrite a follow-up as a standalone question using chat history."""

    if not history:
        return question

    conversation = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in history[-MAX_HISTORY_PAIRS:]
    )

    system_prompt = (
        "You rewrite follow-up questions into standalone questions. "
        "Use the conversation only to resolve references such as he, she, "
        "it, they, this, and that. Do not answer the question. "
        "Do not add facts. Return only the rewritten question."
    )

    user_prompt = (
        f"Conversation history:\n{conversation}\n\n"
        f"Latest question: {question}\n\n"
        "Standalone question:"
    )

    completion = llm.complete(system_prompt, user_prompt)
    rewritten = completion.text.strip()

    return rewritten or question

def create_app(
    services: Services | None = None,
) -> FastAPI:

    # Configure structured JSON logging.
    configure_logging(get_settings().log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initialize_database()

        if getattr(app.state, "services", None) is None:
            try:
                app.state.services = build_services()

                logger.info(
                    "Base services ready: %s",
                    app.state.services.collection,
                )

                # Restore previously uploaded documents.
                saved_documents = get_all_documents()
                app.state.documents = {}
                app.state.sessions = {}

                for document in saved_documents:
                    document_id = document["document_id"]

                    try:
                        restored_services = await run_in_threadpool(
                            _restore_document_services,
                            document,
                            app.state.services,
                        )

                        app.state.documents[document_id] = (
                            restored_services
                        )

                        logger.info(
                            "Restored document: %s",
                            document_id,
                        )

                    except Exception:
                        logger.exception(
                            "Failed to restore document: %s",
                            document_id,
                        )

            except RagError as exc:
                app.state.startup_error = exc

                logger.error(
                    "Startup degraded: %s",
                    exc,
                )

        yield

    app = FastAPI(
        title="PaperLens AI",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

    app.state.services = services
    app.state.startup_error = None
    app.state.documents = {}

    # ---------------------------------------------------------
    # Request logging middleware
    # ---------------------------------------------------------

    @app.middleware("http")
    async def log_requests(
        request: Request,
        call_next,
    ):
        start_time = time.perf_counter()

        try:
            response = await call_next(request)

            duration_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            logger.info(
                "Request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )

            return response

        except Exception:
            duration_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            logger.exception(
                "Request failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": duration_ms,
                },
            )

            raise

    # ---------------------------------------------------------
    # Exception handlers
    # ---------------------------------------------------------

    @app.exception_handler(RagError)
    async def _handle_rag_error(
        request: Request,
        exc: RagError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.to_dict()
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "request validation failed",
                    "detail": jsonable_encoder(exc.errors()),
                }
            },
        )
    @app.exception_handler(Exception)
    async def _handle_unexpected_error(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled application error")

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected error occurred.",
                }
            },
        )

    # ---------------------------------------------------------
    # Health endpoint
    # ---------------------------------------------------------

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["ops"],
    )
    async def health(
        request: Request,
        response: Response,
    ) -> HealthResponse:

        services_ = getattr(
            request.app.state,
            "services",
            None,
        )

        if services_ is None:
            startup_error = getattr(
                request.app.state,
                "startup_error",
                None,
            )

            response.status_code = 503

            return HealthResponse(
                status="not_ready",
                collection="-",
                points=0,
                bm25_chunks=0,
                llm_provider="-",
                llm_model=str(
                    startup_error or "not initialised"
                ),
                version=__version__,
            )

        info = await run_in_threadpool(
            services_.health
        )

        response.status_code = (
            200 if info["status"] == "ok" else 503
        )

        return HealthResponse(**info)

    # ---------------------------------------------------------
    # Upload endpoint
    # ---------------------------------------------------------

    @app.post(
        "/upload",
        response_model=UploadResponse,
        tags=["rag"],
    )
    async def upload_pdf(
        request: Request,
        file: UploadFile = File(...),
    ):

        if (
            not file.filename
            or not file.filename.lower().endswith(".pdf")
        ):
            raise HTTPException(
                status_code=400,
                detail="Please upload a PDF file",
            )

        base = getattr(
            request.app.state,
            "services",
            None,
        )

        if base is None:
            raise HTTPException(
                status_code=503,
                detail="RAG services are not ready",
            )

        document_id = uuid.uuid4().hex

        upload_dir = Path("data/uploads")
        upload_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        pdf_path = upload_dir / f"{document_id}.pdf"

        content = await file.read(MAX_UPLOAD_SIZE + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty",
            )

        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF file size exceeds the 10 MB limit.",
            )

        pdf_path.write_bytes(content)

        try:
            document_services = await run_in_threadpool(
                _index_uploaded_pdf,
                pdf_path,
                document_id,
                base,
            )

        except Exception as exc:
            logger.exception("PDF indexing failed")

            raise HTTPException(
                status_code=500,
                detail="PDF indexing failed due to an internal error.",
            ) from exc

        pages = len(
            load_pdf(
                pdf_path,
                doc_id=document_id,
            )
        )

        save_document(
            document_id=document_id,
            filename=file.filename,
            pdf_path=str(pdf_path),
            pages=pages,
            chunks=document_services.chunks,
            collection=document_services.collection,
        )

        request.app.state.documents[document_id] = (
            document_services
        )

        return UploadResponse(
            document_id=document_id,
            filename=file.filename,
            pages=pages,
            chunks=document_services.chunks,
            collection=document_services.collection,
            message="PDF uploaded and indexed successfully",
        )

    # ---------------------------------------------------------
    # List documents endpoint
    # ---------------------------------------------------------

    @app.get(
        "/documents",
        tags=["rag"],
    )
    async def list_documents():
        return get_all_documents()

    
    # ---------------------------------------------------------
    # Ask endpoint with conversational memory
    # ---------------------------------------------------------

    
    # ---------------------------------------------------------
    # Ask endpoint: document RAG + general AI chat
    # ---------------------------------------------------------

    @app.post(
        "/ask",
        response_model=AskResponse,
        tags=["rag"],
    )
    async def ask(
        payload: AskRequest,
        request: Request,
    ) -> AskResponse:

        # Select the active mode.
        document_mode = payload.document_id is not None

        if document_mode:
            services_ = request.app.state.documents.get(
                payload.document_id
            )

            if services_ is None:
                raise HTTPException(
                    status_code=404,
                    detail="Document not found. Upload the PDF again.",
                )
        else:
            # General chat uses the base LLM service.
            services_ = get_services(request)

        # Create or reuse a conversation session.
        session_id = payload.session_id or uuid.uuid4().hex

        sessions = request.app.state.sessions
        session = sessions.get(session_id)

        if session is None:
            session = {
                "document_id": payload.document_id,
                "history": [],
            }
            sessions[session_id] = session

        elif session["document_id"] != payload.document_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    "This session belongs to a different document. "
                    "Start a new chat."
                ),
            )

        history = session["history"]

        # Rewrite follow-up questions using the current session only.
        standalone_question = await run_in_threadpool(
            _rewrite_follow_up,
            payload.question,
            history,
            services_.pipeline.llm,
        )

        start_time = time.perf_counter()

        if document_mode:
            # Document mode: retrieve context using RAG.
            result = await run_in_threadpool(
                services_.pipeline.answer,
                standalone_question,
                payload.top_n,
            )

            response_data = _to_response(result)

        else:
            # General mode: LLM-only, NO document retrieval.
            system_prompt = (
                "You are PaperLens AI, a helpful general-purpose AI assistant. "
                "Answer the user's question clearly and accurately. "
                "Do not claim that your answer comes from an uploaded document. "
                "Use conversation history only to understand follow-up questions."
            )

            completion = await run_in_threadpool(
                services_.pipeline.llm.complete,
                system_prompt,
                standalone_question,
            )

            answer = completion.text.strip()

            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            response_data = AskResponse(
                answer=answer,
                answerable=True,
                citations=[],
                contexts=[],
                timings_ms={
                    "total": elapsed_ms,
                    "llm": elapsed_ms,
                },
                usage=Usage(
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    model="general-chat",
                ),
                config="general-chat",
            )

        # Save the original question and assistant answer.
        history.append(
            {
                "question": payload.question,
                "answer": response_data.answer,
            }
        )

        session["history"] = history[-MAX_HISTORY_PAIRS:]

        response_data.session_id = session_id

        return response_data



    return app


app = create_app()