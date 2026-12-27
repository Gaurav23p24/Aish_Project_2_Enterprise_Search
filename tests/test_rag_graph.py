import asyncio
import json
from collections.abc import Sequence

import pytest
from openai.lib._pydantic import to_strict_json_schema

from enterprise_search.graph.generator import AnswerGenerator, InvalidAnswerError, format_context
from enterprise_search.graph.rag_graph import RagPipeline
from enterprise_search.schemas import (
    AbstainReason,
    AnswerStatus,
    Chunk,
    Citation,
    CitedAnswer,
    Claim,
    RagResult,
    RetrievedChunk,
)
from tests.fakes import FakeOpenAI, make_chunk

LIMIT_10, LIMIT_50, UNSEEN = (
    make_chunk("The upload limit is 10 MiB", 1),
    make_chunk("The upload limit is 50 MiB", 2),
    make_chunk("Lunch is at noon", 3),
)


class StubRetriever:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.found = [RetrievedChunk(chunk=c, retrieval_score=0.5) for c in chunks]
        self.limit = 0

    async def search(self, question: str, limit: int) -> list[RetrievedChunk]:
        self.limit = limit
        return self.found


class StubReranker:
    def __init__(self, scores: Sequence[float]) -> None:
        self.scores = scores
        self.limit = 0

    async def rerank(
        self, question: str, candidates: Sequence[RetrievedChunk], limit: int
    ) -> list[RetrievedChunk]:
        """Leaves out the candidates that have no score."""
        self.limit = limit
        return [
            candidate.model_copy(update={"rerank_score": score})
            for candidate, score in zip(candidates, self.scores, strict=False)
        ]


class StubGenerator:
    def __init__(self, answer: CitedAnswer | None) -> None:
        self.answer = answer
        self.calls = 0

    async def generate(self, question: str, context: Sequence[RetrievedChunk]) -> CitedAnswer:
        self.calls += 1
        if self.answer is None:
            raise InvalidAnswerError("cut off")
        return self.answer


def cite(chunk: Chunk) -> Citation:
    return Citation(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)


def answer(
    *claims: tuple[str, list[Citation]],
    status: AnswerStatus = AnswerStatus.ANSWERED,
    text: str = "The limit is 10 MiB.",
) -> CitedAnswer:
    return CitedAnswer(
        status=status,
        answer=text,
        claims=tuple(Claim(text=t, citations=tuple(c)) for t, c in claims),
    )


def ask(
    generated: CitedAnswer | None,
    *,
    scores: Sequence[float] = (0.9, 0.6),
    generator: StubGenerator | None = None,
) -> RagResult:
    pipeline = RagPipeline(
        StubRetriever([LIMIT_10, LIMIT_50, UNSEEN]),
        StubReranker(scores),
        generator or StubGenerator(generated),
        k_retrieve=50,
        k_rerank=8,
        min_rerank_score=0.3,
    )
    return asyncio.run(pipeline.ask("What is the upload limit?"))


# --- Paths through the graph ---


def test_cited_answer_passes_unchanged() -> None:
    expected = answer(("The limit is 10 MiB.", [cite(LIMIT_10)]))
    result = ask(expected)
    assert result.answer == expected
    assert result.abstain_reason is None
    assert result.rejected_citations == ()
    assert [r.chunk for r in result.context] == [LIMIT_10, LIMIT_50]


def test_limits_reach_retrieval_and_reranking() -> None:
    retriever, reranker = StubRetriever([LIMIT_10]), StubReranker([0.9])
    generator = StubGenerator(answer(("x", [cite(LIMIT_10)])))
    pipeline = RagPipeline(
        retriever, reranker, generator, k_retrieve=50, k_rerank=8, min_rerank_score=0.3
    )
    asyncio.run(pipeline.ask("?"))
    assert (retriever.limit, reranker.limit) == (50, 8)


@pytest.mark.parametrize("scores", [(0.29, 0.1), ()])
def test_weak_or_no_evidence_abstains_without_calling_the_model(scores: tuple[float, ...]) -> None:
    generator = StubGenerator(None)
    result = ask(None, scores=scores, generator=generator)
    assert result.answer.status is AnswerStatus.INFO_NOT_FOUND
    assert result.abstain_reason is AbstainReason.WEAK_EVIDENCE
    assert result.latency_ms.generate == 0
    assert generator.calls == 0


def test_a_score_at_the_threshold_is_enough() -> None:
    assert ask(answer(("x", [cite(LIMIT_10)])), scores=(0.3,)).abstain_reason is None


def test_the_model_can_abstain_itself() -> None:
    draft = answer(status=AnswerStatus.INFO_NOT_FOUND, text="The documents do not say.")
    result = ask(draft)
    assert result.answer == draft
    assert result.abstain_reason is AbstainReason.NOT_IN_SOURCES


def test_unusable_output_abstains() -> None:
    result = ask(None)
    assert result.answer.status is AnswerStatus.INFO_NOT_FOUND
    assert result.abstain_reason is AbstainReason.INVALID_OUTPUT


def test_conflict_keeps_both_sides() -> None:
    draft = answer(
        ("One document says 10 MiB.", [cite(LIMIT_10)]),
        ("Another says 50 MiB.", [cite(LIMIT_50)]),
        status=AnswerStatus.CONFLICTING_INFO,
        text="The documents disagree: 10 MiB or 50 MiB.",
    )
    result = ask(draft)
    assert result.answer == draft
    assert result.answer.cited_doc_ids == (LIMIT_10.doc_id, LIMIT_50.doc_id)
    assert result.abstain_reason is None


# --- Made-up citations ---

INVENTED = Citation(chunk_id=f"{LIMIT_10.doc_id}:7", doc_id=LIMIT_10.doc_id)
WRONG_PAIR = Citation(chunk_id=LIMIT_10.chunk_id, doc_id=LIMIT_50.doc_id)
NOT_SHOWN = cite(UNSEEN)  # retrieved, but cut by the reranker: the model never saw it


@pytest.mark.parametrize("fake", [INVENTED, WRONG_PAIR, NOT_SHOWN])
def test_a_claim_with_only_a_made_up_citation_sinks_the_answer(fake: Citation) -> None:
    result = ask(answer(("Good.", [cite(LIMIT_10)]), ("Bad.", [fake])))
    assert result.answer.status is AnswerStatus.INFO_NOT_FOUND
    assert result.answer.claims == ()
    assert "10 MiB" not in result.answer.answer
    assert result.abstain_reason is AbstainReason.INVALID_CITATIONS
    assert result.rejected_citations == (f"{fake.chunk_id} | {fake.doc_id}",)


def test_an_extra_made_up_citation_is_removed_and_reported() -> None:
    result = ask(answer(("The limit is 10 MiB.", [INVENTED, cite(LIMIT_10)])))
    assert result.answer == answer(("The limit is 10 MiB.", [cite(LIMIT_10)]))
    assert result.abstain_reason is None
    assert result.rejected_citations == (f"{INVENTED.chunk_id} | {INVENTED.doc_id}",)


def test_a_conflict_left_with_one_document_abstains() -> None:
    draft = answer(
        ("10 MiB.", [cite(LIMIT_10)]),
        ("50 MiB.", [cite(LIMIT_10), NOT_SHOWN]),
        status=AnswerStatus.CONFLICTING_INFO,
    )
    result = ask(draft)
    assert result.abstain_reason is AbstainReason.INVALID_CITATIONS


def test_a_made_up_id_in_the_text_is_caught() -> None:
    claim = ("x", [cite(LIMIT_10)])
    assert ask(answer(claim, text=f"See {LIMIT_10.chunk_id}.")).abstain_reason is None
    result = ask(answer(claim, text=f"See {INVENTED.chunk_id}."))
    assert result.abstain_reason is AbstainReason.INVALID_CITATIONS
    assert result.rejected_citations == (INVENTED.chunk_id,)


# --- Generator ---

CONTEXT = [RetrievedChunk(chunk=c, retrieval_score=0.5) for c in (LIMIT_10, LIMIT_50)]


def generate(server: FakeOpenAI) -> CitedAnswer:
    async def go() -> CitedAnswer:
        async with server.client() as client:
            return await AnswerGenerator(client, "some-model", 500).generate("Limit?", CONTEXT)

    return asyncio.run(go())


def test_generator_tags_chunks_and_parses_the_answer() -> None:
    server = FakeOpenAI()
    expected = answer(("The limit is 10 MiB.", [cite(LIMIT_10)]))
    server.answers = [expected.model_dump(mode="json")]
    assert generate(server) == expected
    [prompt] = server.prompts
    assert (prompt["model"], prompt["max_output_tokens"]) == ("some-model", 500)
    assert prompt["store"] is False
    assert prompt["text"]["format"]["strict"] is True
    for chunk in (LIMIT_10, LIMIT_50):
        assert f"[{chunk.chunk_id} | {chunk.doc_id} | slack]\n{chunk.text}" in prompt["input"]
    assert prompt["input"].startswith(f"Excerpts:\n\n{format_context(CONTEXT)}")
    assert prompt["input"].endswith("Question: Limit?")


@pytest.mark.parametrize(
    "output",
    [
        '{"status": "answered", "answer": "The li',  # cut off
        {"status": "answered", "answer": "10 MiB", "claims": []},
        {
            "status": "conflicting_info",
            "answer": "10 or 50",
            "claims": [{"text": "10", "citations": [cite(LIMIT_10).model_dump()]}],
        },
    ],
)
def test_generator_rejects_output_that_breaks_the_contract(output: object) -> None:
    server = FakeOpenAI()
    server.answers = [output]  # type: ignore[list-item]
    with pytest.raises(InvalidAnswerError):
        generate(server)


def test_schema_sent_to_openai_has_no_default() -> None:
    schema = to_strict_json_schema(CitedAnswer)
    assert '"default"' not in json.dumps(schema)
    assert schema["required"] == ["status", "answer", "claims"]
