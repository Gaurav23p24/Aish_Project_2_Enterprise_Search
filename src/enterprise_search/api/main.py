"""HTTP API. Run with `uvicorn enterprise_search.api.main:app`.

There is no authentication yet: do not expose it beyond localhost.
"""

import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import httpx
import structlog
from cohere.core.api_error import ApiError as CohereError
from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import AfterValidator, AwareDatetime, StringConstraints
from qdrant_client.http.exceptions import ApiException as QdrantError

from enterprise_search.config import get_settings
from enterprise_search.graph.generator import AnswerGenerator
from enterprise_search.graph.rag_graph import RagPipeline
from enterprise_search.ingestion.embedder import SparseEmbedder, openai_client
from enterprise_search.ingestion.loader import normalize_text
from enterprise_search.logging_config import configure_logging
from enterprise_search.retrieval.qdrant_store import QdrantStore, open_async_qdrant
from enterprise_search.retrieval.reranker import CohereReranker, cohere_client
from enterprise_search.schemas import (
    AbstainReason,
    AnswerStatus,
    Claim,
    Contract,
    DocId,
    RagResult,
    SourceType,
    StageLatency,
)

log = structlog.get_logger()

UPSTREAM_ERRORS = (OpenAIError, CohereError, QdrantError, httpx.HTTPError)


def _clean_question(text: str) -> str:
    text = normalize_text(text).strip()  # as document text was, so that terms match
    if not text:
        raise ValueError("question is blank")
    return text


class QueryRequest(Contract):
    question: Annotated[str, StringConstraints(max_length=2000), AfterValidator(_clean_question)]


class CitedSource(Contract):
    chunk_id: str
    doc_id: DocId
    source_type: SourceType
    title: str
    created_at: AwareDatetime | None


class QueryLatency(StageLatency):
    total: float


class QueryResponse(Contract):
    request_id: str
    status: AnswerStatus
    answer: str
    claims: tuple[Claim, ...]
    citations: tuple[CitedSource, ...]  # every source cited by `claims`, once
    abstained: bool
    abstain_reason: AbstainReason | None
    rejected_citations: tuple[str, ...]  # made up by the model and removed
    latency_ms: QueryLatency


class HealthResponse(Contract):
    status: str
    indexed_chunks: int


@dataclass(frozen=True)
class Service:
    pipeline: RagPipeline
    store: QdrantStore


@asynccontextmanager
async def service_from_settings() -> AsyncIterator[Service]:
    settings = get_settings()
    configure_logging(settings.log_level)
    if settings.openai_api_key is None or settings.cohere_api_key is None:
        raise RuntimeError("OPENAI_API_KEY and COHERE_API_KEY must both be set, see .env.example")
    qdrant = open_async_qdrant(settings)
    openai = openai_client(
        settings.openai_api_key.get_secret_value(), settings.query_max_retries
    ).with_options(timeout=settings.query_timeout_seconds)
    cohere = cohere_client(
        settings.cohere_api_key.get_secret_value(),
        settings.query_max_retries,
        settings.query_timeout_seconds,
    )
    try:
        async with openai, cohere:
            store = QdrantStore(
                qdrant,
                settings.qdrant_collection,
                openai,
                SparseEmbedder(settings.bm25_average_length),
                dense_model=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
            )
            await store.check()
            pipeline = RagPipeline(
                store,
                CohereReranker(cohere, settings.rerank_model),
                AnswerGenerator(
                    openai, settings.generation_model, settings.generation_max_output_tokens
                ),
                k_retrieve=settings.k_retrieve,
                k_rerank=settings.k_rerank,
                min_rerank_score=settings.min_rerank_score,
            )
            yield Service(pipeline, store)
    finally:
        await qdrant.close()


def to_response(result: RagResult, request_id: str, total_ms: float) -> QueryResponse:
    chunks = {retrieved.chunk.chunk_id: retrieved.chunk for retrieved in result.context}
    cited = dict.fromkeys(c.chunk_id for claim in result.answer.claims for c in claim.citations)
    return QueryResponse(
        request_id=request_id,
        status=result.answer.status,
        answer=result.answer.answer,
        claims=result.answer.claims,
        citations=tuple(
            CitedSource(
                chunk_id=chunk_id,
                doc_id=chunks[chunk_id].doc_id,
                source_type=chunks[chunk_id].source_type,
                title=chunks[chunk_id].title,
                created_at=chunks[chunk_id].created_at,
            )
            for chunk_id in cited
        ),
        abstained=result.abstain_reason is not None,
        abstain_reason=result.abstain_reason,
        rejected_citations=result.rejected_citations,
        latency_ms=QueryLatency(**result.latency_ms.model_dump(), total=total_ms),
    )


def create_app(
    open_service: Callable[[], AbstractAsyncContextManager[Service]] = service_from_settings,
) -> FastAPI:
    services: list[Service] = []

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with open_service() as service:
            services.append(service)
            yield
            services.clear()

    app = FastAPI(title="Enterprise Search", lifespan=lifespan)

    @app.get("/health")
    async def health() -> HealthResponse:
        try:
            return HealthResponse(status="ok", indexed_chunks=await services[0].store.count())
        except UPSTREAM_ERRORS as exc:
            log.exception("health_check_failed")
            raise HTTPException(503, "search index unavailable") from exc

    @app.post("/query")
    async def query(request: QueryRequest) -> QueryResponse:
        request_id = uuid.uuid4().hex
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            started = time.perf_counter()
            try:
                result = await services[0].pipeline.ask(request.question)
            except UPSTREAM_ERRORS as exc:
                log.exception("query_failed")
                raise HTTPException(
                    503, f"an upstream service is unavailable (request {request_id})"
                ) from exc
            return to_response(result, request_id, round((time.perf_counter() - started) * 1000, 1))

    return app


app = create_app()
