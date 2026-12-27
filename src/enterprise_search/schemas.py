"""Core domain contracts shared by ingestion, retrieval, generation and evaluation."""

import hashlib
import re
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)
from pydantic.config import JsonDict

DOC_ID_PATTERN = r"^dsid_[0-9a-f]{32}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"

DocId = Annotated[str, StringConstraints(pattern=DOC_ID_PATTERN)]
Sha256 = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]
NonBlank = Annotated[str, StringConstraints(pattern=re.compile(r"\S"))]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SourceType(StrEnum):
    CONFLUENCE = "confluence"
    FIREFLIES = "fireflies"
    GITHUB = "github"
    GMAIL = "gmail"
    GOOGLE_DRIVE = "google_drive"
    HUBSPOT = "hubspot"
    JIRA = "jira"
    LINEAR = "linear"
    SLACK = "slack"


class Contract(BaseModel):
    """Immutable and strict about unknown fields, so contract drift fails loudly."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Section(Contract):
    """One content field of a document. List fields keep their items (comments, emails...)
    separate so the chunker can split on real boundaries."""

    name: NonBlank
    items: tuple[NonBlank, ...] = Field(min_length=1)


class Document(Contract):
    doc_id: DocId
    source_type: SourceType
    title: NonBlank
    sections: tuple[Section, ...] = Field(min_length=1)
    created_at: AwareDatetime | None
    updated_at: AwareDatetime | None = None
    source_path: str
    content_hash: Sha256

    @property
    def content(self) -> str:
        return render_sections(self.sections)

    @model_validator(mode="after")
    def _hash_matches_content(self) -> Self:
        if self.content_hash != document_hash(self.title, self.sections):
            raise ValueError("content_hash does not match title and sections")
        return self


def render_sections(sections: tuple[Section, ...]) -> str:
    return "\n\n".join("\n".join(section.items) for section in sections)


def document_hash(title: str, sections: tuple[Section, ...]) -> str:
    return sha256_text(f"{title}\n\n{render_sections(sections)}")


class Chunk(Contract):
    chunk_id: NonBlank
    doc_id: DocId
    source_type: SourceType
    title: NonBlank
    created_at: AwareDatetime | None
    chunk_index: int = Field(ge=0)
    text: NonBlank
    content_hash: Sha256
    token_count: int = Field(gt=0)

    @model_validator(mode="after")
    def _hash_matches_text(self) -> Self:
        if self.content_hash != sha256_text(self.text):
            raise ValueError("content_hash does not match text")
        return self


class RetrievedChunk(Contract):
    chunk: Chunk
    retrieval_score: float
    rerank_score: float | None = None


class Citation(Contract):
    chunk_id: NonBlank
    doc_id: DocId


class Claim(Contract):
    """A factual statement. It cannot exist without at least one citation."""

    text: NonBlank
    citations: tuple[Citation, ...] = Field(min_length=1)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INFO_NOT_FOUND = "info_not_found"
    CONFLICTING_INFO = "conflicting_info"


def _drop_default(schema: JsonDict) -> None:
    schema.pop("default", None)


class CitedAnswer(Contract):
    """Checks structure only. Whether cited IDs were really retrieved is checked against the
    retrieval set after generation."""

    status: AnswerStatus
    answer: NonBlank
    # The generator sends this schema to OpenAI, whose strict mode is not documented to accept
    # `default`.
    claims: tuple[Claim, ...] = Field(default=(), json_schema_extra=_drop_default)

    @property
    def cited_doc_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.doc_id for claim in self.claims for c in claim.citations))

    @model_validator(mode="after")
    def _status_is_supported(self) -> Self:
        if self.status is AnswerStatus.ANSWERED and not self.claims:
            raise ValueError("an answered response needs at least one cited claim")
        if self.status is AnswerStatus.CONFLICTING_INFO and len(self.cited_doc_ids) < 2:
            raise ValueError("a conflict must cite at least two different documents")
        return self


class AbstainReason(StrEnum):
    WEAK_EVIDENCE = "weak_evidence"  # nothing retrieved is relevant enough to ask the model
    NOT_IN_SOURCES = "not_in_sources"  # the model read the sources and found no answer
    INVALID_CITATIONS = "invalid_citations"  # a statement was left without a real source
    INVALID_OUTPUT = "invalid_output"  # refused, cut off, or against the `CitedAnswer` rules


class StageLatency(Contract):
    """Milliseconds. A stage that did not run took 0."""

    retrieve: float = 0
    rerank: float = 0
    generate: float = 0


class RagResult(Contract):
    answer: CitedAnswer
    context: tuple[RetrievedChunk, ...]  # what the generator could see, best first
    abstain_reason: AbstainReason | None
    rejected_citations: tuple[str, ...]  # IDs the model made up, removed from `answer`
    latency_ms: StageLatency

    @model_validator(mode="after")
    def _abstention_has_a_reason(self) -> Self:
        abstained = self.answer.status is AnswerStatus.INFO_NOT_FOUND
        if abstained != (self.abstain_reason is not None):
            raise ValueError("abstain_reason must be set exactly when the answer abstains")
        return self
