import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest
from cohere.core.api_error import ApiError
from qdrant_client import AsyncQdrantClient, models

from enterprise_search.config import Settings
from enterprise_search.ingestion.indexer import chunk_payload, embedding_config, point_id
from enterprise_search.retrieval.qdrant_store import QdrantStore, open_async_qdrant
from enterprise_search.retrieval.reranker import CohereReranker
from enterprise_search.schemas import Chunk, RetrievedChunk
from tests.fakes import (
    DIMENSIONS,
    FakeCohere,
    FakeOpenAI,
    fake_vector,
    make_chunk,
    sparse_embedder,
)

MODEL = "text-embedding-3-large"
CHUNKS = [
    make_chunk("Rotate the payment gateway certificate", 1),
    make_chunk("Error code ZX81 means the disk is full", 2),
    make_chunk("Quarterly planning notes for the platform team", 3),
]


async def filled_client(chunks: Sequence[Chunk], average_length: float = 10) -> AsyncQdrantClient:
    client = AsyncQdrantClient(":memory:")
    sparse = sparse_embedder(average_length)
    await client.create_collection(
        "chunks",
        vectors_config={
            "dense": models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        metadata=embedding_config(MODEL, DIMENSIONS, sparse),
    )
    terms = sparse.embed([chunk.text for chunk in chunks])
    await client.upsert(
        "chunks",
        [
            models.PointStruct(
                id=point_id(chunk.chunk_id),
                vector={"dense": fake_vector(chunk.text), "sparse": vector},
                payload=chunk_payload(chunk),
            )
            for chunk, vector in zip(chunks, terms, strict=True)
        ],
    )
    return client


def make_store(client: AsyncQdrantClient, server: FakeOpenAI) -> QdrantStore:
    return QdrantStore(
        client,
        "chunks",
        server.client(),
        sparse_embedder(10),
        dense_model=MODEL,
        dimensions=DIMENSIONS,
    )


def search(question: str, limit: int = 50) -> list[RetrievedChunk]:
    async def go() -> list[RetrievedChunk]:
        store = make_store(await filled_client(CHUNKS), FakeOpenAI())
        await store.check()
        assert await store.count() == len(CHUNKS)
        return await store.search(question, limit)

    return asyncio.run(go())


# --- Hybrid search ---


def test_search_returns_whole_chunks_best_first() -> None:
    found = search("what does ZX81 mean")
    assert {r.chunk.chunk_id for r in found} == {c.chunk_id for c in CHUNKS}
    assert {r.chunk.chunk_id: r.chunk for r in found} == {c.chunk_id: c for c in CHUNKS}
    scores = [r.retrieval_score for r in found]
    assert scores == sorted(scores, reverse=True)
    assert all(r.rerank_score is None for r in found)
    assert len(search("what does ZX81 mean", limit=2)) == 2


def test_both_vectors_contribute() -> None:
    """The dense fake only matches identical text, so a keyword hit must come from BM25."""
    keyword = search("ZX81")
    assert CHUNKS[1] in [r.chunk for r in keyword[:2]]
    exact = search(CHUNKS[2].text)
    assert exact[0].chunk == CHUNKS[2]
    # First in both lists beats first in one list.
    assert exact[0].retrieval_score > keyword[1].retrieval_score


def test_a_question_of_stopwords_still_searches() -> None:
    assert sparse_embedder(10).embed_query("what is it").indices == []
    assert len(search("what is it")) == len(CHUNKS)


def test_missing_or_incompatible_collections_are_refused() -> None:
    async def check(client: AsyncQdrantClient) -> None:
        await make_store(client, FakeOpenAI()).check()

    with pytest.raises(RuntimeError, match="does not exist"):
        asyncio.run(check(AsyncQdrantClient(":memory:")))

    async def other() -> None:
        await check(await filled_client(CHUNKS, average_length=99))

    with pytest.raises(ValueError, match="not be comparable"):
        asyncio.run(other())


def test_a_missing_index_is_not_silently_created(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", qdrant_url=None)
    with pytest.raises(RuntimeError, match="no index at"):
        open_async_qdrant(settings)
    assert not settings.data_dir.exists()


# --- Reranker ---

CANDIDATES = [RetrievedChunk(chunk=chunk, retrieval_score=0.5) for chunk in CHUNKS]


def by_length(text: str) -> float:
    return len(text) / 100


def rerank(server: FakeCohere, limit: int, retries: int = 0) -> list[RetrievedChunk]:
    async def go() -> list[RetrievedChunk]:
        async with server.client(retries) as client:
            reranker = CohereReranker(client, "rerank-v4.0-pro")
            return await reranker.rerank("why?", CANDIDATES, limit)

    return asyncio.run(go())


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("cohere.core.http_client.asyncio.sleep", sleep)
    return delays


def test_rerank_reorders_scores_and_cuts() -> None:
    server = FakeCohere(by_length)
    top = rerank(server, limit=2)
    assert [r.chunk for r in top] == [CHUNKS[2], CHUNKS[0]]
    assert [r.rerank_score for r in top] == [by_length(r.chunk.text) for r in top]
    assert all(r.retrieval_score == 0.5 for r in top)
    [request] = server.requests
    assert request["model"] == "rerank-v4.0-pro"
    assert request["query"] == "why?"
    assert request["documents"] == [c.text for c in CHUNKS]


def test_rerank_never_asks_for_more_than_it_has() -> None:
    server = FakeCohere(by_length)
    assert len(rerank(server, limit=8)) == 3
    assert server.requests[0]["top_n"] == 3


def test_nothing_to_rerank_costs_nothing() -> None:
    server = FakeCohere(by_length)

    async def go() -> list[RetrievedChunk]:
        return await CohereReranker(server.client(), "m").rerank("why?", [], 8)

    assert asyncio.run(go()) == []
    assert server.requests == []


def test_transient_rerank_errors_are_logged_and_retried(
    waits: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeCohere(by_length, failures=[429, 503])
    assert len(rerank(server, limit=2, retries=2)) == 2
    assert len(server.requests) == 3
    assert [0.9, 1.8] <= waits <= [1.1, 2.2]
    assert capsys.readouterr().out.count("cohere_error") == 2


def test_rerank_gives_up_loudly(waits: list[float]) -> None:
    server = FakeCohere(by_length, failures=[503] * 9)
    with pytest.raises(ApiError):
        rerank(server, limit=2, retries=2)
    assert len(server.requests) == 3
