"""Chunk, embed and upsert documents into a Qdrant collection for hybrid search.

Run with `python -m enterprise_search.ingestion.indexer --dry-run` to see the cost first. A run
only touches the documents it is given: a document deleted at the source stays in the index.
"""

import argparse
import asyncio
import sys
import time
import uuid
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path

import structlog
from qdrant_client import QdrantClient, models

from enterprise_search.config import Settings, get_settings
from enterprise_search.ingestion.chunker import Chunker
from enterprise_search.ingestion.embedder import (
    BM25_MODEL,
    DenseEmbedder,
    EmbeddingCache,
    SparseEmbedder,
    openai_client,
)
from enterprise_search.ingestion.loader import read_documents
from enterprise_search.logging_config import configure_logging
from enterprise_search.schemas import Chunk, Contract, Document

log = structlog.get_logger()

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
PAYLOAD_INDEXES = {
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "source_type": models.PayloadSchemaType.KEYWORD,
    "created_at": models.PayloadSchemaType.DATETIME,
}

DOCUMENTS_PER_WINDOW = 256
POINTS_PER_REQUEST = 128  # about 8 MB of JSON, well below Qdrant's 32 MB request limit
_POINT_NAMESPACE = uuid.UUID("6f1d3c52-8a0e-5b7f-9c44-2d1e7a90b6e3")  # changing it orphans points

Payload = dict[str, object]


class IndexReport(Contract):
    """`total_chunks` is the sum of `skipped`, `reused` and `embedded`."""

    dry_run: bool
    total_chunks: int
    skipped: int  # already in the collection and unchanged
    reused: int  # (re)indexed with a vector that was already paid for
    embedded: int  # sent to OpenAI
    tokens: int
    cost_usd: float
    stale_removed: int  # left over from an earlier version of a document in this run
    elapsed_seconds: float


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def chunk_payload(chunk: Chunk) -> Payload:
    """The whole chunk, so it can be rebuilt from a search hit. A missing `created_at` is stored
    as null: range filters skip it and `IsNull` finds it."""
    return chunk.model_dump(mode="json")


def embedding_config(dense_model: str, dimensions: int, sparse: SparseEmbedder) -> Payload:
    """Stored with the collection, to tell which vectors it holds."""
    return {
        "dense_model": dense_model,
        "dimensions": dimensions,
        "sparse_model": BM25_MODEL,
        "bm25_average_length": sparse.average_length,
    }


def check_embedding_config(name: str, found: Payload | None, expected: Payload) -> None:
    if found != expected:
        raise ValueError(
            f"collection {name!r} was built with {found}, not {expected}:"
            " vectors would not be comparable, use another QDRANT_COLLECTION"
        )


class ChunkCollection:
    """The Qdrant collection that holds the chunks."""

    def __init__(
        self,
        client: QdrantClient,
        name: str,
        *,
        dense_model: str,
        dimensions: int,
        sparse: SparseEmbedder,
    ) -> None:
        self._client = client
        self._name = name
        self._dimensions = dimensions
        self._sparse = sparse
        self._embedding = embedding_config(dense_model, dimensions, sparse)
        self._exists = client.collection_exists(name)
        if self._exists:
            found = client.get_collection(name).config.metadata
            check_embedding_config(name, found, self._embedding)

    def create(self) -> None:
        """Safe to repeat, so a run that crashed halfway through creation is completed."""
        if not self._exists:
            self._client.create_collection(
                self._name,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=self._dimensions, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                metadata=self._embedding,
            )
            self._exists = True
        with warnings.catch_warnings():
            # Local mode scans instead, which is fine at slice size.
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            for field, schema in PAYLOAD_INDEXES.items():
                self._client.create_payload_index(self._name, field, field_schema=schema)

    def stored(self, doc_ids: Sequence[str]) -> dict[str, Payload]:
        """Payloads of every point that belongs to these documents, by point ID."""
        if not self._exists:
            return {}
        of_documents = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))]
        )
        found: dict[str, Payload] = {}
        offset = None
        while True:
            records, offset = self._client.scroll(
                self._name, scroll_filter=of_documents, limit=1000, offset=offset
            )
            found.update((str(record.id), record.payload or {}) for record in records)
            if offset is None:
                return found

    def upsert(self, chunks: Sequence[Chunk], dense: Mapping[str, list[float]]) -> None:
        sparse = self._sparse.embed([chunk.text for chunk in chunks])
        self._client.upsert(
            self._name,
            points=[
                models.PointStruct(
                    id=point_id(chunk.chunk_id),
                    vector={DENSE_VECTOR: dense[chunk.content_hash], SPARSE_VECTOR: terms},
                    payload=chunk_payload(chunk),
                )
                for chunk, terms in zip(chunks, sparse, strict=True)
            ],
        )

    def delete(self, ids: Iterable[str]) -> None:
        self._client.delete(self._name, points_selector=models.PointIdsList(points=list(ids)))


async def index_documents(
    documents: Iterable[Document],
    chunker: Chunker,
    collection: ChunkCollection,
    cache: EmbeddingCache,
    embedder: DenseEmbedder | None,
    usd_per_million_tokens: float,
) -> IndexReport:
    """Without an embedder this is a dry run: it counts, but cannot call OpenAI or write."""
    started = time.perf_counter()
    total = skipped = embedded = tokens = stale_removed = 0
    sent: set[str] = set()  # a dry run does not fill the cache, but must count repeats once
    if embedder is not None:
        collection.create()
    remaining = iter(documents)
    while window := list(islice(remaining, DOCUMENTS_PER_WINDOW)):
        chunks = {point_id(c.chunk_id): c for doc in window for c in chunker.chunk(doc)}
        stored = collection.stored([document.doc_id for document in window])
        changed = [c for key, c in chunks.items() if stored.get(key) != chunk_payload(c)]
        by_hash = {chunk.content_hash: chunk for chunk in changed}
        new = by_hash.keys() - cache.known(by_hash) - sent
        stale = stored.keys() - chunks.keys()

        if embedder is None:
            tokens += sum(by_hash[content_hash].token_count for content_hash in new)
        else:
            tokens += await embedder.embed(changed)
            for part in _parts(changed, POINTS_PER_REQUEST):
                collection.upsert(part, cache.get({chunk.content_hash for chunk in part}))
            if stale:
                collection.delete(stale)
        sent |= new
        total += len(chunks)
        skipped += len(chunks) - len(changed)
        embedded += len(new)
        stale_removed += len(stale)
        log.info(
            "window_planned" if embedder is None else "window_indexed",
            chunks=total,
            skipped=skipped,
            embedded=embedded,
            tokens=tokens,
        )

    return IndexReport(
        dry_run=embedder is None,
        total_chunks=total,
        skipped=skipped,
        reused=total - skipped - embedded,
        embedded=embedded,
        tokens=tokens,
        cost_usd=tokens / 1_000_000 * usd_per_million_tokens,
        stale_removed=stale_removed,
        elapsed_seconds=time.perf_counter() - started,
    )


def _parts(chunks: Sequence[Chunk], size: int) -> Iterator[Sequence[Chunk]]:
    return (chunks[start : start + size] for start in range(0, len(chunks), size))


def format_report(report: IndexReport) -> str:
    dry = report.dry_run
    rows = [
        ("total chunks", f"{report.total_chunks:,}"),
        ("skipped (already indexed)", f"{report.skipped:,}"),
        ("reused (vector in cache)", f"{report.reused:,}"),
        ("to embed" if dry else "newly embedded", f"{report.embedded:,}"),
        ("tokens to send" if dry else "tokens sent", f"{report.tokens:,}"),
        ("estimated cost", f"${report.cost_usd:.4f}"),
        ("stale to remove" if dry else "stale removed", f"{report.stale_removed:,}"),
        ("elapsed", f"{report.elapsed_seconds:.1f}s"),
    ]
    title = "DRY RUN: nothing was sent or written" if dry else "INDEXED"
    return "\n".join([title, *(f"  {name:<27}{value:>12}" for name, value in rows)]) + "\n"


def open_qdrant(settings: Settings, *, dry_run: bool) -> QdrantClient:
    if settings.qdrant_url:
        key = settings.qdrant_api_key
        return QdrantClient(
            url=settings.qdrant_url, api_key=key.get_secret_value() if key else None, timeout=60
        )
    if dry_run and not settings.qdrant_path.exists():
        return QdrantClient(":memory:")  # opening the path would create it
    return QdrantClient(path=str(settings.qdrant_path))


async def run(settings: Settings, slice_file: Path, *, dry_run: bool) -> IndexReport:
    if not slice_file.is_file():
        raise SystemExit(f"{slice_file} not found, build it with `python -m evals.build_slice`")
    if not dry_run and settings.openai_api_key is None:
        raise SystemExit("OPENAI_API_KEY is not set. Add it to .env, or use --dry-run.")

    cache_file = settings.embedding_cache_file
    cache = EmbeddingCache(
        None if dry_run and not cache_file.exists() else cache_file,
        settings.embedding_model,
        settings.embedding_dimensions,
    )
    client = open_qdrant(settings, dry_run=dry_run)
    openai = None
    if not dry_run and settings.openai_api_key is not None:
        openai = openai_client(
            settings.openai_api_key.get_secret_value(), settings.embedding_max_retries
        )
    try:
        return await index_documents(
            read_documents(slice_file),
            Chunker.from_settings(settings),
            ChunkCollection(
                client,
                settings.qdrant_collection,
                dense_model=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                sparse=SparseEmbedder(settings.bm25_average_length),
            ),
            cache,
            DenseEmbedder.from_settings(settings, openai, cache) if openai else None,
            settings.embedding_usd_per_million_tokens,
        )
    finally:
        if openai is not None:
            await openai.close()
        client.close()
        cache.close()


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Index a slice of documents into Qdrant.")
    parser.add_argument("--slice", type=Path, default=settings.slice_file, help="JSONL file")
    parser.add_argument(
        "--dry-run", action="store_true", help="count and price the work, without doing it"
    )
    args = parser.parse_args(argv)
    configure_logging(settings.log_level)
    structlog.contextvars.bind_contextvars(run_id=uuid.uuid4().hex)
    sys.stdout.write(format_report(asyncio.run(run(settings, args.slice, dry_run=args.dry_run))))


if __name__ == "__main__":
    main()
