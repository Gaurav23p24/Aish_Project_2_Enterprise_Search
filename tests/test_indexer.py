import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import openai
import pytest
from pydantic import SecretStr
from qdrant_client import QdrantClient, models

from enterprise_search.config import Settings
from enterprise_search.ingestion import indexer
from enterprise_search.ingestion.indexer import (
    ChunkCollection,
    IndexReport,
    chunk_payload,
    format_report,
    open_qdrant,
    point_id,
)
from enterprise_search.schemas import Chunk, Document
from tests.fakes import (
    CREATED,
    DIMENSIONS,
    FakeOpenAI,
    fake_vector,
    make_chunk,
    make_document,
    sparse_embedder,
)


class Workspace:
    """Runs the real pipeline on disk, with only the OpenAI endpoint replaced."""

    def __init__(self, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.path = path
        self.server = FakeOpenAI()
        self.settings = Settings(
            _env_file=None,
            openai_api_key=SecretStr("test-key"),
            data_dir=path / "data",
            embedding_dimensions=DIMENSIONS,
            chunk_max_tokens=128,
            chunk_overlap_tokens=0,
            embedding_batch_size=1,
            embedding_concurrency=1,
            qdrant_url=None,
        )
        monkeypatch.setattr(indexer, "openai_client", lambda key, retries: self.server.client())
        monkeypatch.setattr(indexer, "SparseEmbedder", sparse_embedder)

    def index(self, documents: Sequence[Document], *, dry_run: bool = False) -> IndexReport:
        slice_file = self.path / "slice.jsonl"
        slice_file.write_text(
            "".join(d.model_dump_json() + "\n" for d in documents), encoding="utf-8"
        )
        return asyncio.run(indexer.run(self.settings, slice_file, dry_run=dry_run))

    def points(self) -> dict[str, models.Record]:
        client = open_qdrant(self.settings, dry_run=False)
        records, _ = client.scroll(self.settings.qdrant_collection, limit=1000, with_vectors=True)
        client.close()
        return {str(record.id): record for record in records}


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    return Workspace(tmp_path, monkeypatch)


def paragraph(topic: str) -> str:
    """Large enough that no two of them share a chunk."""
    return f"## {topic}\n" + " ".join(f"The {topic} step {i} is checked." for i in range(10))


def counts(report: IndexReport) -> tuple[int, int, int, int]:
    return report.skipped, report.reused, report.embedded, report.stale_removed


DOCUMENTS = [
    make_document(1, paragraph("kafka"), paragraph("redis")),
    make_document(2, paragraph("billing")),
]


# --- Idempotency ---


def test_rerun_skips_indexed_chunks_and_calls_nothing(workspace: Workspace) -> None:
    first = workspace.index(DOCUMENTS)
    assert counts(first) == (0, 0, 3, 0)
    assert first.tokens > 0
    before = workspace.points()
    assert len(before) == 3

    workspace.server.requests.clear()
    second = workspace.index(DOCUMENTS)
    assert counts(second) == (3, 0, 0, 0)
    assert (second.tokens, second.cost_usd) == (0, 0)
    assert workspace.server.requests == []
    assert workspace.points() == before


def test_qdrant_alone_is_enough_to_skip(workspace: Workspace) -> None:
    workspace.index(DOCUMENTS)
    workspace.settings.embedding_cache_file.unlink()
    workspace.server.requests.clear()
    assert counts(workspace.index(DOCUMENTS)) == (3, 0, 0, 0)
    assert workspace.server.requests == []


def test_a_new_collection_reuses_paid_vectors(workspace: Workspace) -> None:
    workspace.index(DOCUMENTS)
    before = workspace.points()
    workspace.server.requests.clear()
    workspace.settings.qdrant_collection = "rebuilt"
    assert counts(workspace.index(DOCUMENTS)) == (0, 3, 0, 0)
    assert workspace.server.requests == []
    assert workspace.points() == before


def test_an_edit_embeds_only_what_changed_and_removes_leftovers(workspace: Workspace) -> None:
    workspace.index(
        [make_document(1, *map(paragraph, ("intro", "dropped", "removed"))), DOCUMENTS[1]]
    )
    workspace.server.requests.clear()

    edited = make_document(1, paragraph("intro"), paragraph("rewritten"))
    dry = workspace.index([edited], dry_run=True)
    assert counts(dry) == (1, 0, 1, 1)
    assert len(workspace.points()) == 4

    assert counts(workspace.index([edited])) == (1, 0, 1, 1)
    [text] = workspace.server.texts
    assert "rewritten" in text
    texts = [str((r.payload or {})["text"]) for r in workspace.points().values()]
    assert len(texts) == 3  # document 2 was not in this run and stays
    assert not any("dropped" in text or "removed" in text for text in texts)


def test_a_metadata_change_is_reindexed_for_free(workspace: Workspace) -> None:
    workspace.index([make_document(1, paragraph("a"))])
    workspace.server.requests.clear()
    later = CREATED.replace(hour=20)  # same day, so the chunk text is the same
    assert counts(workspace.index([make_document(1, paragraph("a"), created_at=later)])) == (
        0,
        1,
        0,
        0,
    )
    assert workspace.server.requests == []
    [record] = workspace.points().values()
    assert (record.payload or {})["created_at"] == "2026-03-14T20:30:00Z"


def test_a_failed_run_resumes_without_paying_again(workspace: Workspace) -> None:
    workspace.server.fail_on_text = "billing"
    with pytest.raises(openai.InternalServerError):
        workspace.index(DOCUMENTS)
    paid = [text for text in workspace.server.texts if "billing" not in text]
    assert len(paid) == 2

    workspace.server.fail_on_text = None
    workspace.server.requests.clear()
    assert counts(workspace.index(DOCUMENTS)) == (0, 2, 1, 0)
    assert not set(paid) & set(workspace.server.texts)
    assert len(workspace.points()) == 3


def test_identical_chunks_are_paid_for_once_but_both_indexed(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer, "DOCUMENTS_PER_WINDOW", 1)  # repeats span windows too
    twins = [make_document(n, paragraph("same")) for n in (1, 2)]
    assert counts(workspace.index(twins, dry_run=True)) == (0, 1, 1, 0)
    assert counts(workspace.index(twins)) == (0, 1, 1, 0)
    assert len(workspace.server.texts) == 1
    assert len(workspace.points()) == 2


# --- Dry run ---


def test_dry_run_counts_without_calling_or_writing(workspace: Workspace) -> None:
    workspace.settings.openai_api_key = None
    report = workspace.index(DOCUMENTS, dry_run=True)
    assert counts(report) == (0, 0, 3, 0)
    assert report.tokens > 0
    assert report.cost_usd == pytest.approx(report.tokens * 0.13 / 1_000_000)
    assert workspace.server.requests == []
    assert not workspace.settings.data_dir.exists()


def test_live_run_needs_a_key_and_a_slice(workspace: Workspace) -> None:
    with pytest.raises(SystemExit, match="not found"):
        asyncio.run(indexer.run(workspace.settings, Path("missing.jsonl"), dry_run=False))
    workspace.settings.openai_api_key = None
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        workspace.index(DOCUMENTS)
    assert not workspace.settings.data_dir.exists()


# --- Collection ---


def collection(client: QdrantClient, average_length: float = 10) -> ChunkCollection:
    return ChunkCollection(
        client,
        "chunks",
        dense_model="text-embedding-3-large",
        dimensions=DIMENSIONS,
        sparse=sparse_embedder(average_length),
    )


def fill(client: QdrantClient, chunks: Sequence[Chunk]) -> None:
    target = collection(client)
    target.create()
    target.upsert(chunks, {c.content_hash: fake_vector(c.text) for c in chunks})


def test_collection_has_dense_and_sparse_vectors_and_payload_indexes() -> None:
    client = MagicMock(spec=QdrantClient)  # embedded Qdrant ignores payload indexes
    client.collection_exists.return_value = False
    collection(client).create()

    created: dict[str, Any] = client.create_collection.call_args.kwargs
    assert created["vectors_config"] == {
        "dense": models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)
    }
    assert created["sparse_vectors_config"] == {
        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
    }
    indexes = {
        call.args[1]: call.kwargs["field_schema"]
        for call in client.create_payload_index.call_args_list
    }
    assert indexes == {"doc_id": "keyword", "source_type": "keyword", "created_at": "datetime"}


def test_collection_built_with_other_embeddings_is_refused() -> None:
    client = QdrantClient(":memory:")
    collection(client).create()
    collection(client).create()  # same settings: fine, and safe to repeat
    with pytest.raises(ValueError, match="QDRANT_COLLECTION"):
        collection(client, average_length=99)


def test_missing_dates_are_stored_and_filtered_cleanly() -> None:
    dated = make_chunk("dated", 1)
    undated = make_chunk("undated", 2).model_copy(update={"created_at": None})
    client = QdrantClient(":memory:")
    fill(client, [dated, undated])

    def matching(condition: models.Condition) -> list[Chunk]:
        records, _ = client.scroll("chunks", scroll_filter=models.Filter(must=[condition]))
        return [Chunk.model_validate(record.payload) for record in records]

    since = models.DatetimeRange(gte=CREATED.replace(year=2000))
    assert matching(models.FieldCondition(key="created_at", range=since)) == [dated]
    no_date = models.IsNullCondition(is_null=models.PayloadField(key="created_at"))
    assert matching(no_date) == [undated]


def test_hybrid_query_finds_the_chunk() -> None:
    chunks = [
        make_chunk("Rotate the payment gateway certificate", 1),
        make_chunk("Error code ZX81 means the disk is full", 2),
        make_chunk("Quarterly planning notes for the platform team", 3),
    ]
    client = QdrantClient(":memory:")
    fill(client, chunks)
    [terms] = sparse_embedder(10).embed(["ZX81"])
    [keyword] = client.query_points("chunks", query=terms, using="sparse").points
    assert (keyword.payload or {}) == chunk_payload(chunks[1])

    fused = client.query_points(
        "chunks",
        prefetch=[
            models.Prefetch(query=terms, using="sparse"),
            models.Prefetch(query=fake_vector(chunks[1].text), using="dense"),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
    ).points
    assert fused[0].id == point_id(chunks[1].chunk_id)


def test_point_ids_never_change() -> None:
    """A different value here would duplicate every point already indexed."""
    assert point_id("dsid_" + "a" * 32 + ":0") == "0818111f-d306-5553-b75a-04e2113ddace"


def test_qdrant_url_switches_to_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    monkeypatch.setattr(indexer, "QdrantClient", client)
    settings = Settings(_env_file=None, qdrant_url="http://qdrant:6333", qdrant_api_key="k")
    open_qdrant(settings, dry_run=True)
    client.assert_called_once_with(url="http://qdrant:6333", api_key="k", timeout=60)


# --- Report ---


def test_report_lists_every_figure() -> None:
    report = IndexReport(
        dry_run=False,
        total_chunks=7000,
        skipped=5000,
        reused=500,
        embedded=1500,
        tokens=600_000,
        cost_usd=0.078,
        stale_removed=2,
        elapsed_seconds=12.34,
    )
    values = [line.split()[-1] for line in format_report(report).splitlines()[1:]]
    assert values == ["7,000", "5,000", "500", "1,500", "600,000", "$0.0780", "2", "12.3s"]
    dry = format_report(report.model_copy(update={"dry_run": True}))
    assert "nothing was sent" in dry
    assert "to embed" in dry
