import asyncio
from collections.abc import Sequence
from pathlib import Path

import anyio
import httpx2
import openai
import pytest

from enterprise_search.ingestion.embedder import DenseEmbedder, EmbeddingCache
from enterprise_search.schemas import Chunk
from tests.fakes import DIMENSIONS, FakeOpenAI, fake_vector, make_chunk, sparse_embedder

MODEL = "text-embedding-3-large"


@pytest.fixture
def cache() -> EmbeddingCache:
    return EmbeddingCache(None, MODEL, DIMENSIONS)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Backoff delays the SDK asked for, without waiting for them."""
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(anyio, "sleep", sleep)
    return delays


def embed(
    server: FakeOpenAI,
    cache: EmbeddingCache,
    chunks: Sequence[Chunk],
    *,
    retries: int = 0,
    batch_tokens: int = 1000,
    batch_size: int = 100,
    concurrency: int = 4,
) -> int:
    async def go() -> int:
        async with server.client(retries) as client:
            embedder = DenseEmbedder(
                client,
                cache,
                batch_tokens=batch_tokens,
                batch_size=batch_size,
                concurrency=concurrency,
            )
            return await embedder.embed(chunks)

    return asyncio.run(go())


# --- Cache ---


def test_cache_survives_reopening_and_is_keyed_by_model_and_dimensions(tmp_path: Path) -> None:
    path = tmp_path / "new" / "cache.sqlite"
    cache = EmbeddingCache(path, MODEL, 2)
    cache.put({"a": [0.5, -1.0]})
    cache.close()

    cache = EmbeddingCache(path, MODEL, 2)
    assert cache.get(["a", "b"]) == {"a": [0.5, -1.0]}
    cache.close()
    for other in (EmbeddingCache(path, "other", 2), EmbeddingCache(path, MODEL, 3)):
        assert other.known(["a"]) == set()
        other.close()


def test_cache_handles_more_hashes_than_one_statement_allows(cache: EmbeddingCache) -> None:
    hashes = [str(i) for i in range(1201)]
    cache.put(dict.fromkeys(hashes, [0.0] * DIMENSIONS))
    assert cache.known([*hashes, "missing"]) == set(hashes)


# --- Dense ---


def test_vectors_match_their_text_and_billed_tokens_are_returned(cache: EmbeddingCache) -> None:
    chunks = [make_chunk(text) for text in ("one", "two words", "now three words")]
    assert embed(FakeOpenAI(), cache, chunks) == 6
    assert cache.get(c.content_hash for c in chunks) == {
        c.content_hash: fake_vector(c.text) for c in chunks
    }


def test_known_and_repeated_content_is_not_sent(cache: EmbeddingCache) -> None:
    server = FakeOpenAI()
    embed(server, cache, [make_chunk("old")])
    embed(server, cache, [make_chunk("old"), make_chunk("new", 1), make_chunk("new", 2)])
    assert server.requests == [["old"], ["new"]]
    assert embed(server, cache, [make_chunk("old")]) == 0
    assert len(server.requests) == 2


def test_batches_respect_token_and_size_limits(cache: EmbeddingCache) -> None:
    server = FakeOpenAI()
    sizes = [60, 40, 1, 1, 1, 1, 100]
    chunks = [make_chunk(f"text{i}", tokens=n) for i, n in enumerate(sizes)]
    embed(server, cache, chunks, batch_tokens=100, batch_size=3)
    assert sorted(server.requests) == [
        ["text0", "text1"],
        ["text2", "text3", "text4"],
        ["text5"],
        ["text6"],
    ]


def test_concurrency_is_bounded(cache: EmbeddingCache) -> None:
    server = FakeOpenAI()
    embed(server, cache, [make_chunk(str(i)) for i in range(12)], batch_size=1, concurrency=3)
    assert len(server.requests) == 12
    assert server.most_active == 3


def test_429_and_5xx_are_retried_with_exponential_backoff_and_jitter(
    cache: EmbeddingCache, waits: list[float]
) -> None:
    server = FakeOpenAI([httpx2.Response(status) for status in (429, 429, 503, 500)])
    chunk = make_chunk("hello")
    assert embed(server, cache, [chunk], retries=4) == 1
    assert server.requests == [["hello"]] * 5
    assert len(waits) == 4
    for wait, longest in zip(waits, (0.5, 1, 2, 4), strict=True):
        assert 0.75 * longest <= wait <= longest
    assert len({wait / longest for wait, longest in zip(waits, (0.5, 1, 2, 4), strict=True)}) > 1
    assert cache.known([chunk.content_hash])


def test_retry_after_from_the_server_wins(cache: EmbeddingCache, waits: list[float]) -> None:
    server = FakeOpenAI([httpx2.Response(429, headers={"retry-after": "37"})])
    embed(server, cache, [make_chunk("hello")], retries=1)
    assert waits == [pytest.approx(37)]


def test_retries_are_bounded(cache: EmbeddingCache, waits: list[float]) -> None:
    server = FakeOpenAI([httpx2.Response(429)] * 9)
    with pytest.raises(openai.RateLimitError):
        embed(server, cache, [make_chunk("hello")], retries=3)
    assert len(server.requests) == 4


def test_client_errors_are_not_retried(cache: EmbeddingCache) -> None:
    server = FakeOpenAI([httpx2.Response(401)])
    with pytest.raises(openai.AuthenticationError):
        embed(server, cache, [make_chunk("hello")], retries=5)
    assert len(server.requests) == 1


def test_batches_that_succeed_are_kept_when_another_fails(cache: EmbeddingCache) -> None:
    server = FakeOpenAI([httpx2.Response(400)])
    chunks = [make_chunk(str(i)) for i in range(4)]
    with pytest.raises(openai.BadRequestError):
        embed(server, cache, chunks, batch_size=1)
    assert len(cache.known(c.content_hash for c in chunks)) == 3


def test_vectors_of_the_wrong_size_are_rejected(cache: EmbeddingCache) -> None:
    server = FakeOpenAI()
    server.dimensions = DIMENSIONS - 1
    chunk = make_chunk("hello")
    with pytest.raises(ValueError, match="dimensions"):
        embed(server, cache, [chunk])
    assert not cache.known([chunk.content_hash])


# --- Sparse ---


def test_bm25_ignores_stopwords_and_inflection() -> None:
    first, second = sparse_embedder(10).embed(["The failing deployments", "deployment failed"])
    assert set(first.indices) == set(second.indices)
    assert len(first.indices) == 2


def test_bm25_weights_repetition_and_normalizes_length() -> None:
    once, twice, diluted = sparse_embedder(10).embed(
        ["kafka", "kafka kafka", "kafka " + " ".join(f"word{i}" for i in range(30))]
    )
    [term] = once.indices
    assert twice.values[0] > once.values[0] > diluted.values[diluted.indices.index(term)]
