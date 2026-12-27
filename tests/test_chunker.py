import hashlib
from datetime import UTC, datetime

import pytest
import tiktoken
from pydantic import ValidationError

from enterprise_search.config import Settings
from enterprise_search.ingestion.chunker import (
    SOURCE_NAMES,
    START_RULES,
    Chunker,
    decode_escaped_newlines,
)
from enterprise_search.schemas import Chunk, Document, Section, SourceType, document_hash

DOC_ID = "dsid_" + "c" * 32
CREATED = datetime(2026, 3, 14, 9, 30, tzinfo=UTC)
MAX_TOKENS = 128


@pytest.fixture(scope="module")
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


@pytest.fixture(scope="module")
def chunker(encoding: tiktoken.Encoding) -> Chunker:
    return Chunker(encoding, max_tokens=MAX_TOKENS, overlap_tokens=0)


def document(
    source: SourceType,
    *sections: tuple[str, list[str]],
    title: str = "Cache rollout",
    created_at: datetime | None = CREATED,
) -> Document:
    parts = tuple(Section(name=name, items=tuple(items)) for name, items in sections)
    return Document(
        doc_id=DOC_ID,
        source_type=source,
        title=title,
        sections=parts,
        created_at=created_at,
        source_path="x.json",
        content_hash=document_hash(title, parts),
    )


def bodies(chunks: list[Chunk]) -> list[str]:
    return [chunk.text.split("\n\n", 1)[1] for chunk in chunks]


def prose(topic: str, sentences: int = 7) -> str:
    return " ".join(f"The {topic} step number {i} is checked twice." for i in range(sentences))


def squash(text: str) -> str:
    return "".join(text.split())


# --- Source strategies ---


@pytest.mark.parametrize("source", [SourceType.CONFLUENCE, SourceType.GOOGLE_DRIVE])
@pytest.mark.parametrize(
    "heading",
    [
        "## {}",
        "h2. {}",
        "**{}**",
        "{}\n=====",
        "{}:",
        "{}",
        "2) {}",
        "{}\n",  # a title line set apart by blank lines
    ],
)
def test_documents_split_at_headings(chunker: Chunker, source: SourceType, heading: str) -> None:
    names = ("Purpose", "Rollback", "Owners")
    content = "\n\n".join(f"{heading.format(name)}\n{prose(name)}" for name in names)
    chunks = bodies(chunker.chunk(document(source, ("content", [content]))))
    assert len(chunks) == 3
    for name, body in zip(names, chunks, strict=True):
        assert body.startswith(heading.format(name).split("\n")[0])
        assert body.count("step number") == 7


def test_heading_stays_with_its_first_subsection(chunker: Chunker) -> None:
    content = f"# Intro\n{prose('intro', 6)}\n\n# Operations\n\n## Restart\n{prose('restart')}"
    first, second = bodies(chunker.chunk(document(SourceType.CONFLUENCE, ("body", [content]))))
    assert "Operations" not in first
    assert second.startswith("# Operations\n\n## Restart\nThe restart")


def test_small_sections_share_a_chunk(chunker: Chunker) -> None:
    content = "# A\nShort.\n\n# B\nAlso short."
    assert bodies(chunker.chunk(document(SourceType.CONFLUENCE, ("body", [content])))) == [content]


@pytest.mark.parametrize(
    ("source", "field", "speakers"),
    [
        (SourceType.SLACK, "messages", ("maria", "deploy-bot", "oliver (Oliver Kim)")),
        (
            SourceType.FIREFLIES,
            "body",
            ("[00:00] Ava (Redwood AE)", "00:18 Dr. Laura", "Lina - PM"),
        ),
    ],
)
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_conversations_split_between_turns(
    chunker: Chunker, source: SourceType, field: str, speakers: tuple[str, ...], gap: str
) -> None:
    turns = [f"{speaker}: {prose('deploy')}" for speaker in speakers]
    chunks = chunker.chunk(document(source, (field, [gap.join(turns)])))
    assert bodies(chunks) == turns


def test_labels_and_code_do_not_start_a_turn(chunker: Chunker) -> None:
    second = f"sam: {prose('fix', 5)}\nNote: keep this with sam.\n```\nlevel: debug\n```"
    text = f"maria: {prose('deploy')}\n{second}"
    assert bodies(chunker.chunk(document(SourceType.SLACK, ("text", [text]))))[1] == second


@pytest.mark.parametrize("as_list", [True, False])
def test_email_threads_split_between_messages(chunker: Chunker, as_list: bool) -> None:
    mails = [
        f"From: {name} <{name}@example.com>\nTo: team@example.com\n\n{prose('contract', 6)}"
        for name in ("ana", "ben")
    ]
    items = mails if as_list else ["\n\n".join(mails)]
    assert bodies(chunker.chunk(document(SourceType.GMAIL, ("messages", items)))) == mails


@pytest.mark.parametrize(
    "source", [SourceType.JIRA, SourceType.LINEAR, SourceType.GITHUB, SourceType.HUBSPOT]
)
@pytest.mark.parametrize("as_list", [True, False])
def test_records_keep_fields_and_split_between_comments(
    chunker: Chunker, source: SourceType, as_list: bool
) -> None:
    comments = [f"2026-03-1{i} - Priya Rao: {prose('quota', 5)}" for i in range(3)]
    items = comments if as_list else ["\n".join(comments)]
    doc = document(source, ("description", [prose("limit")]), ("review_comments", items))
    assert bodies(chunker.chunk(doc)) == [
        f"Description:\n{prose('limit')}",
        *(f"Review comments:\n{comment}" for comment in comments),
    ]


def test_undated_author_lines_split_in_records(chunker: Chunker) -> None:
    comments = [f"{who}: {prose('retry')}" for who in ("Mina Haddad (review)", "Elena Popov")]
    chunks = chunker.chunk(document(SourceType.GITHUB, ("conversation", ["\n\n".join(comments)])))
    assert bodies(chunks) == [f"Conversation:\n{comment}" for comment in comments]


def test_every_source_type_has_a_strategy_and_a_name() -> None:
    assert set(START_RULES) == set(SOURCE_NAMES) == set(SourceType)


# --- Token budget, fallback splitting and overlap ---


@pytest.mark.parametrize("overlap", [0, 32])
@pytest.mark.parametrize("source", list(SourceType))
@pytest.mark.parametrize(
    "text",
    [
        "\n\n".join(prose(f"paragraph{i}", 4) for i in range(8)),
        "\n".join(f"- item {i} has a short description" for i in range(80)),
        prose("sentence", 60),
        "word " * 900,
        "x9Zq" * 700,
        "日本語のログ🚀" * 120,
        "<|endoftext|> " * 100,
    ],
    ids=["paragraphs", "lines", "sentences", "words", "no-spaces", "multibyte", "special-token"],
)
def test_oversized_unit_is_split_within_budget_without_loss(
    encoding: tiktoken.Encoding, source: SourceType, text: str, overlap: int
) -> None:
    chunker = Chunker(encoding, max_tokens=MAX_TOKENS, overlap_tokens=overlap)
    chunks = chunker.chunk(document(source, ("content", [text])))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count == len(encoding.encode_ordinary(chunk.text)) <= MAX_TOKENS
        assert "\ufffd" not in chunk.text
    if overlap == 0:
        parts = [body.removeprefix("[Continued]\n") for body in bodies(chunks)]
        assert squash("".join(parts)) == squash(text)


def test_continuation_names_the_field_and_author(chunker: Chunker) -> None:
    comments = [f"2026-03-14 - Priya Rao: {prose('quota', 30)}", "2026-03-15 - Sam Lee: done"]
    chunks = bodies(chunker.chunk(document(SourceType.JIRA, ("comments", comments))))
    assert chunks[0].startswith("Comments:\n2026-03-14 - Priya Rao: The")
    assert chunks[1].startswith("[Continued: Comments > 2026-03-14 - Priya Rao]\nThe quota")


@pytest.mark.parametrize(
    "text",
    [prose("deploy", 40), "\n\n".join(prose(f"phase{i}", 5) for i in range(8))],
    ids=["whole-sentences", "end-of-a-paragraph"],
)
def test_overlap_repeats_the_end_of_a_split_unit(encoding: tiktoken.Encoding, text: str) -> None:
    chunker = Chunker(encoding, max_tokens=MAX_TOKENS, overlap_tokens=24)
    first, second, *_ = bodies(
        chunker.chunk(document(SourceType.SLACK, ("text", [f"maria: {text}"])))
    )
    label, _, continued = second.partition("\n")
    assert label == "[Continued: maria]"
    last_two_sentences = ". ".join(first.split(". ")[-2:])
    assert len(encoding.encode_ordinary(last_two_sentences)) <= 24
    assert continued.startswith(last_two_sentences)


def test_overlap_keeps_code_indentation(encoding: tiktoken.Encoding) -> None:
    code = "\n".join(f"    call_{i}(retries=3)" for i in range(8))
    text = "\n\n".join([code] * 4)
    chunker = Chunker(encoding, max_tokens=MAX_TOKENS, overlap_tokens=24)
    second = bodies(chunker.chunk(document(SourceType.JIRA, ("description", [text]))))[1]
    assert second.startswith("[Continued: Description]\n    call_")


def test_overlap_between_messages_is_whole_messages_only(encoding: tiktoken.Encoding) -> None:
    chunker = Chunker(encoding, max_tokens=MAX_TOKENS, overlap_tokens=24)
    turns = [f"ana: {prose('a', 6)}", "ben: Agreed, ship it.", f"cy: {prose('c', 6)}"]
    chunks = bodies(chunker.chunk(document(SourceType.SLACK, ("text", ["\n".join(turns)]))))
    assert chunks == ["\n".join(turns[:2]), "\n".join(turns[1:])]

    long_turns = [f"ana: {prose('a')}", f"ben: {prose('b')}"]
    chunks = bodies(chunker.chunk(document(SourceType.SLACK, ("text", ["\n".join(long_turns)]))))
    assert chunks == long_turns


def test_long_title_is_shortened_in_the_text_only(chunker: Chunker) -> None:
    title = "Quarterly planning 🚀 " * 40
    chunks = chunker.chunk(document(SourceType.JIRA, ("description", ["Body."]), title=title))
    assert chunks[0].title == title
    assert title not in chunks[0].text
    assert chunks[0].token_count <= MAX_TOKENS


@pytest.mark.parametrize(("maximum", "overlap"), [(127, 0), (128, -1), (128, 65)])
def test_unusable_limits_are_rejected(
    encoding: tiktoken.Encoding, maximum: int, overlap: int
) -> None:
    with pytest.raises(ValueError, match="_tokens must be"):
        Chunker(encoding, max_tokens=maximum, overlap_tokens=overlap)


def test_limits_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "200")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "0")
    doc = document(SourceType.CONFLUENCE, ("body", [prose("config", 100)]))
    chunks = Chunker.from_settings(Settings(_env_file=None)).chunk(doc)
    assert 128 < max(chunk.token_count for chunk in chunks) <= 200


# --- Header, metadata and hashing ---


def test_header_and_metadata(chunker: Chunker) -> None:
    [chunk] = chunker.chunk(document(SourceType.GOOGLE_DRIVE, ("content", ["Hello."])))
    assert chunk.text == "Source: Google Drive\nTitle: Cache rollout\nDate: 2026-03-14\n\nHello."
    assert chunk.chunk_id == f"{DOC_ID}:0"
    assert (chunk.doc_id, chunk.source_type) == (DOC_ID, SourceType.GOOGLE_DRIVE)
    assert (chunk.title, chunk.created_at) == ("Cache rollout", CREATED)


def test_missing_date_is_left_out_of_the_header(chunker: Chunker) -> None:
    [chunk] = chunker.chunk(document(SourceType.SLACK, ("text", ["ana: hi"]), created_at=None))
    assert chunk.text == "Source: Slack\nTitle: Cache rollout\n\nana: hi"
    assert chunk.created_at is None


def test_chunking_is_deterministic(encoding: tiktoken.Encoding) -> None:
    doc = document(SourceType.CONFLUENCE, ("body", [f"# A\n{prose('a', 40)}\n\n# B\nEnd."]))
    first, second = (Chunker(encoding, MAX_TOKENS, 24).chunk(doc) for _ in range(2))
    assert first == second
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert len({c.chunk_id for c in first}) == len(first)
    for chunk in first:
        assert chunk.content_hash == hashlib.sha256(chunk.text.encode()).hexdigest()


def test_hash_changes_only_for_chunks_whose_text_changed(chunker: Chunker) -> None:
    def hashes(ending: str) -> list[str]:
        content = f"# A\n{prose('a')}\n\n# B\n{prose('b', 6)} {ending}"
        doc = document(SourceType.CONFLUENCE, ("body", [content]))
        return [chunk.content_hash for chunk in chunker.chunk(doc)]

    before, after = hashes("Old."), hashes("New.")
    assert before[0] == after[0]
    assert before[1] != after[1]


def test_chunk_rejects_a_hash_that_does_not_match(chunker: Chunker) -> None:
    [chunk] = chunker.chunk(document(SourceType.JIRA, ("description", ["Body."])))
    with pytest.raises(ValidationError, match="content_hash"):
        Chunk.model_validate({**chunk.model_dump(), "text": "tampered"})


# --- Escaped line breaks ---


def test_doubly_escaped_text_is_split_like_normal_text(chunker: Chunker) -> None:
    turns = [f"ana: {prose('a')}", f"ben: {prose('b')}"]
    escaped = r"\n\n".join(turns)
    assert bodies(chunker.chunk(document(SourceType.SLACK, ("text", [escaped])))) == turns


@pytest.mark.parametrize(
    "text",
    [r"The key had a trailing \n in it.", 'Run:\nprintf "a\\n\\nb\\nc\\nd\\n"'],
)
def test_mentions_of_an_escape_are_kept(text: str) -> None:
    assert decode_escaped_newlines(text) == text
