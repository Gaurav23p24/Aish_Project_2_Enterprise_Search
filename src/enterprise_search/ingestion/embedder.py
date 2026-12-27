"""Dense (OpenAI) and sparse (local BM25) embeddings, with a persistent cache of paid vectors."""

import asyncio
import sqlite3
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import structlog
from fastembed.sparse.bm25 import Bm25
from openai import AsyncOpenAI, RetryEvent
from qdrant_client.models import SparseVector

from enterprise_search.config import Settings
from enterprise_search.schemas import Chunk

log = structlog.get_logger()

BM25_MODEL = "Qdrant/bm25"
# The model is only a stopword list. It is kept in the package (from Hugging Face commit 22b8d2a)
# so that indexing and querying do not depend on a download.
_BM25_FILES = Path(__file__).parent / "bm25"


class EmbeddingCache:
    """Dense vectors by content hash, in SQLite.

    It is separate from Qdrant so that rebuilding a collection, moving to another server or
    crashing between embedding and upsert never pays for the same text twice.
    """

    def __init__(self, path: Path | None, model: str, dimensions: int) -> None:
        """`path=None` keeps the cache in memory."""
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.dimensions = dimensions
        self._db = sqlite3.connect(path or ":memory:")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (model TEXT, dimensions INTEGER,"
            " content_hash TEXT, vector BLOB NOT NULL,"
            " PRIMARY KEY (model, dimensions, content_hash))"
        )

    def close(self) -> None:
        self._db.close()

    def known(self, hashes: Iterable[str]) -> set[str]:
        return {row[0] for row in self._select("content_hash", hashes)}

    def get(self, hashes: Iterable[str]) -> dict[str, list[float]]:
        rows = self._select("content_hash, vector", hashes)
        return {content_hash: array("f", vector).tolist() for content_hash, vector in rows}

    def put(self, vectors: Mapping[str, Sequence[float]]) -> None:
        with self._db:  # one transaction
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                [
                    (self.model, self.dimensions, content_hash, array("f", vector).tobytes())
                    for content_hash, vector in vectors.items()
                ],
            )

    def _select(self, columns: str, hashes: Iterable[str]) -> Iterator[tuple[str, bytes]]:
        wanted = list(hashes)
        for start in range(0, len(wanted), 500):  # SQLite limits variables per statement
            part = wanted[start : start + 500]
            yield from self._db.execute(
                f"SELECT {columns} FROM embeddings WHERE model = ? AND dimensions = ?"
                f" AND content_hash IN ({','.join('?' * len(part))})",
                (self.model, self.dimensions, *part),
            )


def openai_client(api_key: str, max_retries: int) -> AsyncOpenAI:
    """The SDK retries 408, 409, 429, 5xx and connection errors itself: exponential backoff with
    jitter (0.5s doubling to 8s), or the server's `Retry-After` when it sends one."""
    return AsyncOpenAI(api_key=api_key, max_retries=max_retries, on_retry=_log_retry)


def _log_retry(event: RetryEvent) -> None:
    log.warning(
        "openai_retry",
        status=event.status_code,
        reason=event.reason,
        attempt=event.attempt,
        delay_seconds=round(event.planned_delay, 2),
        openai_request_id=event.request_id,
    )


class DenseEmbedder:
    """Fills an `EmbeddingCache` from the OpenAI embeddings API."""

    def __init__(
        self,
        client: AsyncOpenAI,
        cache: EmbeddingCache,
        *,
        batch_tokens: int,
        batch_size: int,
        concurrency: int,
    ) -> None:
        self._client = client
        self._cache = cache
        self._batch_tokens = batch_tokens
        self._batch_size = batch_size
        self._slots = asyncio.Semaphore(concurrency)

    @classmethod
    def from_settings(
        cls, settings: Settings, client: AsyncOpenAI, cache: EmbeddingCache
    ) -> "DenseEmbedder":
        return cls(
            client,
            cache,
            batch_tokens=settings.embedding_batch_tokens,
            batch_size=settings.embedding_batch_size,
            concurrency=settings.embedding_concurrency,
        )

    async def embed(self, chunks: Iterable[Chunk]) -> int:
        """Embed the chunks whose content is not cached yet. Returns the tokens billed."""
        unique = {chunk.content_hash: chunk for chunk in chunks}
        for content_hash in self._cache.known(unique):
            del unique[content_hash]
        batches = _batches(unique.values(), self._batch_tokens, self._batch_size)
        # Let every batch finish before failing: responses already paid for must reach the cache.
        results = await asyncio.gather(*map(self._embed_batch, batches), return_exceptions=True)
        tokens = 0
        for result in results:
            if isinstance(result, BaseException):
                raise result
            tokens += result
        return tokens

    async def _embed_batch(self, batch: Sequence[Chunk]) -> int:
        async with self._slots:
            response = await self._client.embeddings.create(
                model=self._cache.model,
                dimensions=self._cache.dimensions,
                input=[chunk.text for chunk in batch],
            )
        vectors = {item.index: item.embedding for item in response.data}
        if vectors.keys() != set(range(len(batch))):
            raise ValueError(f"sent {len(batch)} texts, got embeddings {sorted(vectors)}")
        if any(len(vector) != self._cache.dimensions for vector in vectors.values()):
            raise ValueError(f"embeddings do not have {self._cache.dimensions} dimensions")
        self._cache.put({chunk.content_hash: vectors[i] for i, chunk in enumerate(batch)})
        log.info("batch_embedded", chunks=len(batch), tokens=response.usage.total_tokens)
        return response.usage.total_tokens


def _batches(chunks: Iterable[Chunk], max_tokens: int, max_size: int) -> Iterator[list[Chunk]]:
    batch: list[Chunk] = []
    tokens = 0
    for chunk in chunks:
        if batch and (len(batch) == max_size or tokens + chunk.token_count > max_tokens):
            yield batch
            batch, tokens = [], 0
        batch.append(chunk)
        tokens += chunk.token_count
    if batch:
        yield batch


async def embed_query(client: AsyncOpenAI, text: str, model: str, dimensions: int) -> list[float]:
    response = await client.embeddings.create(model=model, dimensions=dimensions, input=[text])
    [item] = response.data
    if len(item.embedding) != dimensions:
        raise ValueError(f"embedding does not have {dimensions} dimensions")
    return item.embedding


class SparseEmbedder:
    """BM25 term weights, computed locally. Qdrant applies the IDF part at query time."""

    def __init__(self, average_length: float) -> None:
        self.average_length = average_length
        self._model = Bm25(BM25_MODEL, avg_len=average_length, specific_model_path=str(_BM25_FILES))

    def embed(self, texts: Sequence[str]) -> list[SparseVector]:
        return [
            SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())
            for vector in self._model.embed(texts)
        ]

    def embed_query(self, text: str) -> SparseVector:
        """Every distinct term weighs 1. Empty if the text has nothing but stopwords."""
        [vector] = self._model.query_embed(text)
        return SparseVector(
            indices=vector.indices.tolist(), values=[float(value) for value in vector.values]
        )
