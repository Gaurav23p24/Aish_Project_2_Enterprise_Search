import io
import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from enterprise_search.ingestion.loader import (
    DocumentParseError,
    RawFile,
    iter_corpus_files,
    normalize_text,
    parse_document,
    parse_timestamp,
)
from enterprise_search.schemas import SourceType

DOC_ID = "dsid_" + "1" * 32


def raw(source: SourceType = SourceType.JIRA, **overrides: Any) -> RawFile:
    record: dict[str, Any] = {
        "summary": "Token accounting",
        "description": "Billed tokens\r\ninclude cached ones.  ",
        "comments": ["2026-03-14 Jordan: filed", "", "2026-03-15 Priya: fixed"],
        "created_at": "2026-03-14",
        "updated_at": "2026-03-15",
        "original_location": "jira/moved-from-here.json",
        "title_field_name": "summary",
        "content_field_names": ["description", "absent", "comments"],
        "dataset_doc_uuid": DOC_ID,
    }
    return RawFile(source, "jira/a.json", json.dumps({**record, **overrides}).encode())


def test_parse_document_keeps_list_items_separate() -> None:
    doc = parse_document(raw())
    assert doc.title == "Token accounting"
    assert [(s.name, s.items) for s in doc.sections] == [
        ("description", ("Billed tokens\ninclude cached ones.",)),
        ("comments", ("2026-03-14 Jordan: filed", "2026-03-15 Priya: fixed")),
    ]
    assert doc.created_at == datetime(2026, 3, 14, tzinfo=UTC)
    assert doc.updated_at == datetime(2026, 3, 15, tzinfo=UTC)


def test_benchmark_noise_marker_is_not_carried_into_the_document() -> None:
    assert "moved-from-here" not in parse_document(raw()).model_dump_json()


def test_hash_ignores_formatting_noise_but_not_content() -> None:
    base = parse_document(raw(description="same text")).content_hash
    assert parse_document(raw(description="same text \r\n")).content_hash == base
    assert parse_document(raw(description="other text")).content_hash != base


@pytest.mark.parametrize(
    "overrides",
    [
        {"dataset_doc_uuid": "not-an-id"},
        {"title_field_name": "missing"},
        {"content_field_names": ["absent"]},
        {"summary": "  "},
    ],
)
def test_malformed_documents_raise(overrides: dict[str, Any]) -> None:
    with pytest.raises(DocumentParseError, match=r"jira/a\.json"):
        parse_document(raw(**overrides))


def test_invalid_json_raises() -> None:
    with pytest.raises(DocumentParseError):
        parse_document(RawFile(SourceType.JIRA, "jira/a.json", b"{"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-01-22", datetime(2025, 1, 22, tzinfo=UTC)),
        ("2025-01-29T16:00:12Z", datetime(2025, 1, 29, 16, 0, 12, tzinfo=UTC)),
        ("2025-05-14T09:12:41-07:00", datetime(2025, 5, 14, 16, 12, 41, tzinfo=UTC)),
        ("1710501234", datetime(2024, 3, 15, 11, 13, 54, tzinfo=UTC)),
        ("1710501234.5", datetime(2024, 3, 15, 11, 13, 54, 500000, tzinfo=UTC)),
        ("last Tuesday", None),
        ("", None),
        (None, None),
        (True, None),
    ],
)
def test_parse_timestamp(value: object, expected: datetime | None) -> None:
    assert parse_timestamp(value) == expected


def test_normalize_text_preserves_indentation_and_symbols() -> None:
    assert normalize_text("a:\r\n    code\u200b  \n\n\n\nx² ™\n") == "a:\n    code\n\nx² ™"


def test_iter_corpus_files_reads_only_source_json(tmp_path: Path) -> None:
    archive = tmp_path / "corpus.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in (
            "repo-abc/README.md",
            "repo-abc/generated_data/initiatives.json",
            "repo-abc/generated_data/sources/slack/eng/x.json",
            "repo-abc/generated_data/sources/slack/notes.txt",
        ):
            info = tarfile.TarInfo(name)
            info.size = 2
            tar.addfile(info, io.BytesIO(b"{}"))
    assert list(iter_corpus_files(archive)) == [
        RawFile(SourceType.SLACK, "slack/eng/x.json", b"{}")
    ]
