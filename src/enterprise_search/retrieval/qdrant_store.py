"""Hybrid search over the chunk collection: dense and BM25 results, fused by rank."""

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models

from enterprise_search.config import Settings
from enterprise_search.ingestion.embedder import SparseEmbedder, embed_query
from enterprise_search.ingestion.indexer import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    check_embedding_config,
    embedding_config,
)
from enterprise_search.schemas import Chunk, RetrievedChunk

BUILD_INDEX = "build it with `python -m enterprise_search.ingestion.indexer`"


def open_async_qdrant(settings: Settings) -> AsyncQdrantClient:
    """Embedded Qdrant allows one process at a time: stop the API before indexing."""
    if settings.qdrant_url:
        key = settings.qdrant_api_key
        return AsyncQdrantClient(
            url=settings.qdrant_url, api_key=key.get_secret_value() if key else None, timeout=30
        )
    if not settings.qdrant_path.exists():  # opening it would create an empty one
        raise RuntimeError(f"no index at {settings.qdrant_path}: {BUILD_INDEX}, or set QDRANT_URL")
    return AsyncQdrantClient(path=str(settings.qdrant_path))


class QdrantStore:
    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        openai: AsyncOpenAI,
        sparse: SparseEmbedder,
        *,
        dense_model: str,
        dimensions: int,
    ) -> None:
        self._client = client
        self._collection = collection
        self._openai = openai
        self._sparse = sparse
        self._dense_model = dense_model
        self._dimensions = dimensions

    async def check(self) -> None:
        """Fail at startup instead of answering from a missing or incompatible collection."""
        if not await self._client.collection_exists(self._collection):
            raise RuntimeError(f"collection {self._collection!r} does not exist: {BUILD_INDEX}")
        info = await self._client.get_collection(self._collection)
        expected = embedding_config(self._dense_model, self._dimensions, self._sparse)
        check_embedding_config(self._collection, info.config.metadata, expected)

    async def count(self) -> int:
        return (await self._client.count(self._collection)).count

    async def search(self, question: str, limit: int) -> list[RetrievedChunk]:
        """Best first. `retrieval_score` is the RRF score: it only ranks, it does not say how
        relevant a chunk is."""
        dense = await embed_query(self._openai, question, self._dense_model, self._dimensions)
        prefetch = [models.Prefetch(query=dense, using=DENSE_VECTOR, limit=limit)]
        terms = self._sparse.embed_query(question)
        if terms.indices:
            prefetch.append(models.Prefetch(query=terms, using=SPARSE_VECTOR, limit=limit))
        response = await self._client.query_points(
            self._collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )
        return [
            RetrievedChunk(chunk=Chunk.model_validate(point.payload), retrieval_score=point.score)
            for point in response.points
        ]
