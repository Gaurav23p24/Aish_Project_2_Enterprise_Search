"""Cohere Rerank: orders candidates by how well they answer the question."""

from collections.abc import Sequence

import httpx
import structlog
from cohere import AsyncClientV2

from enterprise_search.schemas import RetrievedChunk

log = structlog.get_logger()


def cohere_client(
    api_key: str,
    max_retries: int,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncClientV2:
    """The SDK retries 408, 409, 429, 5xx and failed connections itself: exponential backoff with
    jitter from 1s, or the server's `Retry-After`. It does so silently, hence the hook."""
    http = httpx.AsyncClient(
        timeout=timeout, transport=transport, event_hooks={"response": [_log_failure]}
    )
    return AsyncClientV2(api_key=api_key, max_retries=max_retries, httpx_client=http)


async def _log_failure(response: httpx.Response) -> None:
    if response.is_error:
        log.warning(
            "cohere_error",
            status=response.status_code,
            retry_after=response.headers.get("retry-after"),
        )


class CohereReranker:
    def __init__(self, client: AsyncClientV2, model: str) -> None:
        self._client = client
        self._model = model

    async def rerank(
        self, question: str, candidates: Sequence[RetrievedChunk], limit: int
    ) -> list[RetrievedChunk]:
        """The best `limit` candidates, best first. Raises when Cohere stays unavailable: without
        scores there is no evidence check, so falling back to the search order is not safe."""
        if not candidates:
            return []
        response = await self._client.rerank(
            model=self._model,
            query=question,
            documents=[candidate.chunk.text for candidate in candidates],
            top_n=min(limit, len(candidates)),
        )
        ranked = sorted(response.results, key=lambda result: -result.relevance_score)
        log.info(
            "reranked",
            candidates=len(candidates),
            kept=len(ranked),
            top_score=ranked[0].relevance_score if ranked else None,
            top_was_at=ranked[0].index if ranked else None,
        )
        return [
            candidates[result.index].model_copy(update={"rerank_score": result.relevance_score})
            for result in ranked
        ]
