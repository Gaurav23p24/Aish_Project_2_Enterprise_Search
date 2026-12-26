"""Read EnterpriseRAG-Bench source JSON into normalized `Document`s."""

import json
import re
import tarfile
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from pydantic import ValidationError

from enterprise_search.schemas import Document, Section, SourceType, document_hash

SOURCES_MARKER = "generated_data/sources/"

CREATED_FIELDS = ("created_at", "recorded_at", "first_email_at", "first_message_ts")
UPDATED_FIELDS = (
    "updated_at",
    "last_updated",
    "last_modified",
    "last_email_at",
    "last_message_ts",
)

_INVISIBLE = re.compile("[\x00\u200b\u2060\ufeff]")
_TRAILING_SPACE = re.compile(r"[ \t]+(?=\n|$)")
_BLANK_RUN = re.compile(r"\n{3,}")


class DocumentParseError(ValueError):
    """A source file does not match the expected corpus format."""


class RawFile(NamedTuple):
    source_type: SourceType
    path: str  # relative to generated_data/sources/
    data: bytes


def normalize_text(text: str) -> str:
    """Clean text without changing its meaning: indentation is kept for code and lists, and NFC
    (not NFKC) is used so quoted passages still match the source."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_SPACE.sub("", _INVISIBLE.sub("", text))
    return _BLANK_RUN.sub("\n\n", text).strip("\n")


def parse_timestamp(value: object) -> datetime | None:
    """Parse ISO 8601 or Unix seconds. Values without an offset are taken as UTC."""
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        return None
    text = str(value).strip()
    try:
        if re.fullmatch(r"\d{9,10}(\.\d+)?", text):
            return datetime.fromtimestamp(float(text), tz=UTC)
        parsed = datetime.fromisoformat(text)
    except (ValueError, OverflowError, OSError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def iter_corpus_files(archive: Path) -> Iterator[RawFile]:
    """Stream source files from the pinned archive without extracting it."""
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            _, marker, path = member.name.partition(SOURCES_MARKER)
            if not marker or not member.isfile() or not path.endswith(".json"):
                continue
            handle = tar.extractfile(member)
            if handle is not None:
                yield RawFile(SourceType(path.split("/", 1)[0]), path, handle.read())


def parse_document(raw: RawFile) -> Document:
    """Only the title and the fields listed in `content_field_names` become text. Other fields,
    such as `original_location` (which reveals injected benchmark noise), are ignored."""
    try:
        record = json.loads(raw.data)
        title = normalize_text(str(record[record["title_field_name"]])).strip()
        sections = tuple(
            Section(name=name, items=items)
            for name in record["content_field_names"]
            if (items := _to_items(record.get(name)))
        )
        return Document(
            doc_id=record["dataset_doc_uuid"],
            source_type=raw.source_type,
            title=title,
            sections=sections,
            created_at=_first_timestamp(record, CREATED_FIELDS),
            updated_at=_first_timestamp(record, UPDATED_FIELDS),
            source_path=raw.path,
            content_hash=document_hash(title, sections),
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise DocumentParseError(f"{raw.path}: {exc}") from exc


def read_documents(path: Path) -> Iterator[Document]:
    """Read a JSONL file of serialized `Document`s."""
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            yield Document.model_validate_json(line)


def _to_items(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    values = value if isinstance(value, list) else [value]
    texts = (
        v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)
        for v in values
    )
    return tuple(clean for text in texts if (clean := normalize_text(text)).strip())


def _first_timestamp(record: dict[str, object], fields: tuple[str, ...]) -> datetime | None:
    return next((ts for f in fields if (ts := parse_timestamp(record.get(f))) is not None), None)
