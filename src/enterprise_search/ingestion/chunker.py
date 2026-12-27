"""Split documents into token-bounded chunks along the boundaries natural to each source.

A document becomes *units* (a heading section, a message or speaker turn, a ticket field or
comment). Units are packed greedily into chunks and are only cut when one alone exceeds the
budget, first by paragraph, then line, then sentence, then at whitespace.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from typing import NamedTuple

import tiktoken

from enterprise_search.config import Settings
from enterprise_search.schemas import Chunk, Document, SourceType, sha256_text

MIN_MAX_TOKENS = 128

SOURCE_NAMES = {
    SourceType.CONFLUENCE: "Confluence",
    SourceType.FIREFLIES: "Fireflies",
    SourceType.GITHUB: "GitHub",
    SourceType.GMAIL: "Gmail",
    SourceType.GOOGLE_DRIVE: "Google Drive",
    SourceType.HUBSPOT: "HubSpot",
    SourceType.JIRA: "Jira",
    SourceType.LINEAR: "Linear",
    SourceType.SLACK: "Slack",
}

# Field names that say nothing beyond "this is the text", so they are not shown in chunks.
_UNLABELLED_FIELDS = frozenset(
    {
        "body",
        "content",
        "content_continued",
        "messages",
        "raw",
        "raw_emails",
        "text",
        "thread",
        "thread_body",
    }
)

# Tells whether a unit starts at the given line. Never called for lines inside a code fence.
StartRule = Callable[[Sequence[str], int], bool]


# --- Document headings (Confluence, Google Drive) ---

_MARKED_HEADING = re.compile(r"#{1,6} \S|h[1-6]\. \S|\*\*[^*]+\*\*:?$")
_UNDERLINE = re.compile(r"(={3,}|-{3,})$")
_NUMBERED = re.compile(r"\d+(\.\d+)*[.)]? ")
_PLAIN_HEADING = re.compile(r"(\d+(\.\d+)*[.)]? )?[A-Z][^|]{1,78}$")


def _is_heading(lines: Sequence[str], i: int) -> bool:
    line = lines[i]
    if _MARKED_HEADING.match(line):
        return True
    following = lines[i + 1] if i + 1 < len(lines) else ""
    after_break = i == 0 or not lines[i - 1] or _UNDERLINE.match(lines[i - 1]) is not None
    if not after_break or not _PLAIN_HEADING.match(line) or line[-1] in ".!?,;":
        return False
    if ": " in line and not _NUMBERED.match(line):  # "Owner: Priya" is content
        return False
    return line.endswith(":") or bool(following) or len(line.split()) <= 8


def _starts_section(lines: Sequence[str], i: int) -> bool:
    """A heading directly under another heading stays with it, so none is left without text."""
    if not _is_heading(lines, i):
        return False
    above = i - 1
    while above >= 0 and (not lines[above] or _UNDERLINE.match(lines[above])):
        above -= 1
    return above < 0 or not _is_heading(lines, above)


# --- Messages and speaker turns (Slack, Fireflies, Gmail) ---

_CLOCK = r"\[?\(?\d{1,2}:\d{2}(?::\d{2})?\)?\]?"
_TURN = re.compile(
    rf"(?P<clock>{_CLOCK}\s*(?:[-–—]\s*)?)?"  # noqa: RUF001 - dashes occur in transcripts
    r"(?P<name>[\w@][\w.'’-]*(?: [\w.'’&/-]+){0,4}(?: \([^)]{1,60}\))?)"  # noqa: RUF001
    rf"(?: {_CLOCK})?:(?: |$)"
)
# Labels that look like "name:" but continue the current speaker's message.
_NOT_A_SPEAKER = re.compile(
    r"action items|actions?|actual|agenda|asks?|context|cause|error|eta|evidence|example|expected"
    r"|fix|fyi|goals?|hypothesis|impact|input|links?|logs|mitigation|next|next steps|notes?"
    r"|observed|observed output|open questions|options|output|owners?|plan|proposal|questions?"
    r"|repro|request|request id|response|response headers|results?|risks|root cause|snippet"
    r"|status|steps|summary|timeline|timestamp|tl;dr|todo|update|workarounds?",
    re.IGNORECASE,
)


def _starts_turn(lines: Sequence[str], i: int) -> bool:
    turn = _TURN.match(lines[i])
    if turn is None:
        return False
    return turn["clock"] is not None or _NOT_A_SPEAKER.fullmatch(turn["name"]) is None


_MAIL_HEADER = re.compile(r"(To|Cc|Bcc|Date|Sent|Subject|Reply-To): ")
_QUOTE_INTRO = re.compile(r"On .{5,200} wrote:$|-{2,} ?(Original|Forwarded) message", re.IGNORECASE)


def _starts_email(lines: Sequence[str], i: int) -> bool:
    if lines[i].startswith("From: "):
        return i + 1 < len(lines) and _MAIL_HEADER.match(lines[i + 1]) is not None
    return _QUOTE_INTRO.match(lines[i]) is not None


# --- Comments and dated records (Jira, Linear, GitHub, HubSpot) ---

_DATED = re.compile(r"(?:[-*•] )?\[?\d{4}-\d{2}-\d{2}")
_AUTHOR = re.compile(
    r"(?:[A-Z][\w.'’-]*(?: [A-Z][\w.'’-]*){1,3}(?: \([^)]{1,60}\))?"  # noqa: RUF001
    r"|[A-Z][\w.'’-]* \([^)]{1,60}\)): "  # noqa: RUF001
)


def _starts_record(lines: Sequence[str], i: int) -> bool:
    return _DATED.match(lines[i]) is not None or _AUTHOR.match(lines[i]) is not None


START_RULES: dict[SourceType, StartRule] = {
    SourceType.CONFLUENCE: _starts_section,
    SourceType.GOOGLE_DRIVE: _starts_section,
    SourceType.SLACK: _starts_turn,
    SourceType.FIREFLIES: _starts_turn,
    SourceType.GMAIL: _starts_email,
    SourceType.JIRA: _starts_record,
    SourceType.LINEAR: _starts_record,
    SourceType.GITHUB: _starts_record,
    SourceType.HUBSPOT: _starts_record,
}


class _Piece(NamedTuple):
    """A unit, or a part of one that was too large."""

    unit: int
    field: str  # display name of the document field, "" when it carries no information
    label: str  # heading, speaker or author, shown when a chunk starts midway through the unit
    separator: str  # text between this piece and the previous one in the same field
    text: str
    continued: bool = False


def decode_escaped_newlines(text: str) -> str:
    r"""Some corpus fields were escaped twice and hold a literal `\n` instead of line breaks.
    Text that has real line breaks, or only mentions `\n`, is returned unchanged."""
    if "\n" in text or (r"\n\n" not in text and text.count(r"\n") < 4):
        return text
    return text.replace(r"\r", "").replace(r"\n", "\n").replace(r"\"", '"').strip("\n")


def _split_at_starts(text: str, starts: StartRule) -> Iterator[tuple[str, str, bool]]:
    """Yield (separator, text, begins at a detected start). Separators are kept so that joining
    everything restores the original text."""
    lines = text.split("\n")
    cuts = []
    fenced = False
    for i, line in enumerate(lines):
        if not fenced and line and starts(lines, i):
            cuts.append(i)
        if line.count("```") % 2:
            fenced = not fenced
    separator = ""
    for begin, end in pairwise(sorted({0, *cuts, len(lines)})):
        raw = "\n".join(lines[begin:end])
        body = raw.rstrip("\n")
        if body:
            yield separator, body, begin in cuts
        separator = raw[len(body) :] + "\n"


def _label(text: str) -> str:
    first_line = text.split("\n", 1)[0].strip()
    if first_line.startswith("From: "):
        return first_line
    lead = re.match(r".{1,80}?:(?= )", first_line)
    return (lead[0] if lead else first_line).strip("#*: ")


_BREAKS = (re.compile(r"\n{2,}"), re.compile(r"\n"), re.compile(r"(?<=[.!?]) +"))
_LINE_OR_SENTENCE = re.compile(r"\n+|(?<=[.!?]) +")


def _split_keeping_separators(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    parts = []
    separator, start = "", 0
    for match in pattern.finditer(text):
        parts.append((separator, text[start : match.start()]))
        separator, start = match[0], match.end()
    parts.append((separator, text[start:]))
    return [(sep, part) for sep, part in parts if part.strip()]


class Chunker:
    """`max_tokens` is a hard limit on the whole chunk text, context header included."""

    def __init__(self, encoding: tiktoken.Encoding, max_tokens: int, overlap_tokens: int) -> None:
        if max_tokens < MIN_MAX_TOKENS:
            raise ValueError(f"max_tokens must be at least {MIN_MAX_TOKENS}, got {max_tokens}")
        if not 0 <= overlap_tokens <= max_tokens // 2:
            raise ValueError(f"overlap_tokens must be between 0 and {max_tokens // 2}")
        self._encoding = encoding
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> "Chunker":
        encoding = tiktoken.encoding_for_model(settings.embedding_model)
        return cls(encoding, settings.chunk_max_tokens, settings.chunk_overlap_tokens)

    def count_tokens(self, text: str) -> int:
        # encode_ordinary: text such as "<|endoftext|>" in a document is plain content.
        return len(self._encoding.encode_ordinary(text))

    def chunk(self, document: Document) -> list[Chunk]:
        header = self._header(document)
        pieces = [part for unit in self._units(document) for part in self._fit(unit, header)]
        return [
            self._to_chunk(document, index, header + _render(group))
            for index, group in enumerate(self._pack(pieces, header))
        ]

    def _to_chunk(self, document: Document, index: int, text: str) -> Chunk:
        token_count = self.count_tokens(text)
        if token_count > self._max_tokens:
            raise ValueError(f"{document.doc_id}:{index} has {token_count} tokens")
        return Chunk(
            chunk_id=f"{document.doc_id}:{index}",
            doc_id=document.doc_id,
            source_type=document.source_type,
            title=document.title,
            created_at=document.created_at,
            chunk_index=index,
            text=text,
            content_hash=sha256_text(text),
            token_count=token_count,
        )

    def _header(self, document: Document) -> str:
        lines = [
            f"Source: {SOURCE_NAMES[document.source_type]}",
            f"Title: {self._clip(document.title, self._max_tokens // 4)}",
        ]
        if document.created_at is not None:
            lines.append(f"Date: {document.created_at.date().isoformat()}")
        return "\n".join(lines) + "\n\n"

    def _clip(self, text: str, limit: int) -> str:
        tokens = self._encoding.encode_ordinary(text)
        if len(tokens) <= limit:
            return text
        # Cutting between tokens can cut a character in half, which decodes to U+FFFD.
        return self._encoding.decode(tokens[: limit - 1]).rstrip("\ufffd ") + "…"

    def _units(self, document: Document) -> Iterator[_Piece]:
        starts = START_RULES[document.source_type]
        number = 0
        for section in document.sections:
            field = ""
            if section.name not in _UNLABELLED_FIELDS:
                name = section.name.replace("_", " ").strip().capitalize()
                field = self._clip(name, self._max_tokens // 8)
            items = [decode_escaped_newlines(item) for item in section.items]
            between_items = "\n\n" if any("\n" in item for item in items) else "\n"
            for item in items:
                for separator, text, at_start in _split_at_starts(item, starts):
                    labelled = at_start or len(items) > 1
                    label = self._clip(_label(text), self._max_tokens // 8) if labelled else ""
                    yield _Piece(number, field, label, separator or between_items, text)
                    number += 1

    def _fit(self, unit: _Piece, header: str) -> Iterator[_Piece]:
        """Return the unit whole if it fits in a chunk of its own, otherwise in parts."""
        if self.count_tokens(header + _render([unit])) <= self._max_tokens:
            yield unit
            return
        # Leave room for the longest prefix. The spare tokens cover merges across the joins.
        prefix = header + _render([unit._replace(text="", continued=True)])
        limit = self._max_tokens - self.count_tokens(prefix) - 4
        for i, (separator, text) in enumerate(self._break(unit.text, limit)):
            yield unit._replace(
                separator=separator if i else unit.separator, text=text, continued=i > 0
            )

    def _break(self, text: str, limit: int) -> Iterator[tuple[str, str]]:
        if self.count_tokens(text) <= limit or len(text) == 1:
            yield "", text
            return
        for pattern in _BREAKS:
            parts = _split_keeping_separators(text, pattern)
            if len(parts) > 1:
                break
        else:
            parts = _halve(text)
        for outer, part in parts:
            for i, (inner, piece) in enumerate(self._break(part, limit)):
                yield (inner if i else outer), piece

    def _pack(self, pieces: Sequence[_Piece], header: str) -> Iterator[list[_Piece]]:
        header_tokens = self.count_tokens(header)
        group: list[_Piece] = []
        estimate = header_tokens
        for piece in pieces:
            cost = self._cost(piece)
            if group and not self._fits([*group, piece], header, estimate + cost):
                yield group
                group = self._overlap(group, piece)
                while group and not self._fits([*group, piece], header, self._max_tokens):
                    group = group[1:]
                estimate = header_tokens + sum(self._cost(p) for p in group)
            group.append(piece)
            estimate += cost
        if group:
            yield group

    def _cost(self, piece: _Piece) -> int:
        """Tokens this piece can add, assuming its field name has to be shown too."""
        return self.count_tokens(piece.separator + _render([piece]))

    def _fits(self, group: Sequence[_Piece], header: str, estimate: int) -> bool:
        # Token counts are not exactly additive, so the sum only decides clear-cut cases.
        if estimate <= self._max_tokens * 0.9:
            return True
        return self.count_tokens(header + _render(group)) <= self._max_tokens

    def _overlap(self, group: Sequence[_Piece], following: _Piece) -> list[_Piece]:
        """What to repeat from `group` at the start of the next chunk.

        Whole pieces if they fit. Failing that, the last sentences, but only when the same unit
        continues: a loose sentence from another message could be credited to the wrong person.
        """
        kept: list[_Piece] = []
        remaining = self._overlap_tokens
        for piece in reversed(group[1:]):  # never repeat an entire chunk
            remaining -= self.count_tokens(piece.text)
            if remaining < 0:
                break
            kept.insert(0, piece)
        last = group[-1]
        if kept or following.unit != last.unit:
            return kept
        tail = joiner = ""
        for separator, part in reversed(_split_keeping_separators(last.text, _LINE_OR_SENTENCE)):
            candidate = part + joiner + tail
            if self.count_tokens(candidate) > self._overlap_tokens:
                break
            tail, joiner = candidate, separator
        if not tail or tail == last.text:
            return []
        return [last._replace(text=tail, continued=True)]


def _render(group: Sequence[_Piece]) -> str:
    first = group[0]
    if first.continued:
        where = " > ".join(part for part in (first.field, first.label) if part)
        text = f"[Continued: {where}]\n" if where else "[Continued]\n"
    else:
        text = f"{first.field}:\n" if first.field else ""
    text += first.text
    for previous, piece in pairwise(group):
        if piece.field == previous.field:
            text += piece.separator + piece.text
        else:
            text += "\n\n" + (f"{piece.field}:\n" if piece.field else "") + piece.text
    return text


def _halve(text: str) -> list[tuple[str, str]]:
    """Cut near the middle, at a space if there is one in the middle half of the text."""
    middle = len(text) // 2
    cut = text.rfind(" ", len(text) // 4, middle + 1)
    if cut > 0 and text[:cut].strip() and text[cut + 1 :].strip():
        return [("", text[:cut]), (" ", text[cut + 1 :])]
    return [("", text[:middle]), ("", text[middle:])]
