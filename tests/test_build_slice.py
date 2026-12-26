import json
from collections import Counter
from pathlib import Path

import pytest

from enterprise_search.ingestion.loader import RawFile, read_documents
from enterprise_search.schemas import SourceType
from evals import build_slice
from evals.build_slice import allocate, select_documents, write_slice


def doc_id(n: int) -> str:
    return f"dsid_{n:032x}"


def raw(n: int, source: SourceType) -> RawFile:
    record = {
        "title": f"Doc {n}",
        "content": f"Body {n}",
        "title_field_name": "title",
        "content_field_names": ["content"],
        "dataset_doc_uuid": doc_id(n),
    }
    return RawFile(source, f"{source}/{n}.json", json.dumps(record).encode())


@pytest.fixture
def corpus(monkeypatch: pytest.MonkeyPatch) -> list[RawFile]:
    monkeypatch.setattr(build_slice, "MIN_PER_SOURCE", 5)
    slack = [raw(n, SourceType.SLACK) for n in range(300)]
    return slack + [raw(n, SourceType.JIRA) for n in range(300, 330)]


def test_allocate_is_exact_and_respects_floor_and_size() -> None:
    counts = {SourceType.SLACK: 1000, SourceType.JIRA: 50, SourceType.GITHUB: 3}
    quotas = allocate(counts, 100, 10)
    assert sum(quotas.values()) == 100
    assert quotas[SourceType.GITHUB] == 3
    assert quotas[SourceType.JIRA] >= 10
    with pytest.raises(ValueError, match="cannot give"):
        allocate(counts, 5, 10)


def test_slice_has_all_gold_and_the_requested_size(corpus: list[RawFile]) -> None:
    gold = frozenset({doc_id(1), doc_id(301)})
    documents, counts = select_documents(corpus, gold, size=50, seed=1)
    assert len(documents) == 50
    assert gold <= {d.doc_id for d in documents}
    assert counts == {SourceType.SLACK: 300, SourceType.JIRA: 30}
    assert Counter(d.source_type for d in documents)[SourceType.JIRA] >= 6


def test_selection_ignores_file_order_and_depends_on_seed(corpus: list[RawFile]) -> None:
    gold = frozenset({doc_id(1)})
    first, _ = select_documents(corpus, gold, 50, seed=1)
    reordered, _ = select_documents(reversed(corpus), gold, 50, seed=1)
    other_seed, _ = select_documents(corpus, gold, 50, seed=2)
    assert first == reordered
    assert first != other_seed


def test_missing_gold_document_fails(corpus: list[RawFile]) -> None:
    with pytest.raises(ValueError, match="1 gold documents not in corpus"):
        select_documents(corpus, frozenset({doc_id(9999)}), 50, seed=1)


def test_written_slice_round_trips(corpus: list[RawFile], tmp_path: Path) -> None:
    documents, _ = select_documents(corpus, frozenset(), 20, seed=1)
    path = tmp_path / "slices" / "dev.jsonl"
    assert write_slice(documents, path) == write_slice(documents, path)
    assert list(read_documents(path)) == documents
