import pytest
from pydantic import ValidationError

from enterprise_search.schemas import (
    AnswerStatus,
    Citation,
    CitedAnswer,
    Claim,
    Document,
    Section,
    SourceType,
    document_hash,
)

DOC_A = "dsid_" + "a" * 32
DOC_B = "dsid_" + "b" * 32


def claim(*doc_ids: str) -> Claim:
    return Claim(
        text="The limit is 10 MiB.",
        citations=tuple(Citation(chunk_id=f"{d}:0", doc_id=d) for d in doc_ids),
    )


def test_claim_without_citation_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Claim(text="Unsupported.", citations=())


def test_answered_requires_a_claim() -> None:
    with pytest.raises(ValidationError, match="at least one cited claim"):
        CitedAnswer(status=AnswerStatus.ANSWERED, answer="Trust me.")


def test_abstention_needs_no_claims() -> None:
    answer = CitedAnswer(status=AnswerStatus.INFO_NOT_FOUND, answer="Not in the documents.")
    assert answer.cited_doc_ids == ()


def test_conflict_must_cite_two_documents() -> None:
    with pytest.raises(ValidationError, match="two different documents"):
        CitedAnswer(
            status=AnswerStatus.CONFLICTING_INFO, answer="20% or 30%.", claims=(claim(DOC_A),)
        )
    answer = CitedAnswer(
        status=AnswerStatus.CONFLICTING_INFO,
        answer="20% or 30%.",
        claims=(claim(DOC_A), claim(DOC_B, DOC_A)),
    )
    assert answer.cited_doc_ids == (DOC_A, DOC_B)


def test_document_rejects_a_hash_that_does_not_match() -> None:
    sections = (Section(name="content", items=("body",)),)
    fields = {
        "doc_id": DOC_A,
        "source_type": SourceType.JIRA,
        "title": "Title",
        "sections": sections,
        "created_at": None,
        "source_path": "jira/x.json",
    }
    good = document_hash("Title", sections)
    assert Document.model_validate({**fields, "content_hash": good}).content == "body"
    with pytest.raises(ValidationError, match="content_hash"):
        Document.model_validate({**fields, "content_hash": "0" * 64})
