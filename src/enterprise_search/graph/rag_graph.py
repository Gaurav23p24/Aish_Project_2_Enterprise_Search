"""The question answering graph.

retrieve -> rerank -> evidence_check -> generate -> validate_citations -> END
                           |                               |
                           +----------> abstain <----------+
"""

import re
import time
from collections.abc import Sequence
from typing import Protocol, TypedDict

import structlog
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from enterprise_search.graph.generator import InvalidAnswerError
from enterprise_search.schemas import (
    AbstainReason,
    AnswerStatus,
    CitedAnswer,
    RagResult,
    RetrievedChunk,
    StageLatency,
)

log = structlog.get_logger()

NOT_FOUND = "I could not find this information in the indexed documents."
NOT_SUPPORTED = (
    "I found related documents, but could not produce an answer that they fully support."
)

_ID_IN_TEXT = re.compile(r"dsid_\w+(?::\d+)?")


class Retriever(Protocol):
    async def search(self, question: str, limit: int) -> list[RetrievedChunk]: ...


class Reranker(Protocol):
    async def rerank(
        self, question: str, candidates: Sequence[RetrievedChunk], limit: int
    ) -> list[RetrievedChunk]: ...


class Generator(Protocol):
    async def generate(self, question: str, context: Sequence[RetrievedChunk]) -> CitedAnswer: ...


class RagState(TypedDict, total=False):
    question: str  # the only input, the rest is filled in by the nodes
    candidates: list[RetrievedChunk]
    context: list[RetrievedChunk]
    answer: CitedAnswer
    rejected_citations: tuple[str, ...]
    abstain_reason: AbstainReason
    retrieve_ms: float
    rerank_ms: float
    generate_ms: float


def check_citations(
    answer: CitedAnswer, context: Sequence[RetrievedChunk]
) -> tuple[CitedAnswer | None, tuple[str, ...]]:
    """Compare every cited ID with the chunks the model was shown.

    Returns the answer without made-up citations, and the IDs that were made up. The answer is
    None if it cannot stand without them: a claim lost all its sources, a conflict is down to one
    document, or the text itself mentions an unknown ID.
    """
    shown = {(r.chunk.chunk_id, r.chunk.doc_id) for r in context}
    known_ids = {identifier for pair in shown for identifier in pair}
    rejected: dict[str, None] = {}  # an ordered set
    supported = True
    claims = []
    for claim in answer.claims:
        kept = []
        for citation in claim.citations:
            if (citation.chunk_id, citation.doc_id) in shown:
                kept.append(citation)
            else:
                rejected[f"{citation.chunk_id} | {citation.doc_id}"] = None
        supported = supported and bool(kept)
        claims.append((claim.text, kept))
    for text in (answer.answer, *(claim.text for claim in answer.claims)):
        for identifier in _ID_IN_TEXT.findall(text):
            if identifier not in known_ids:
                rejected[identifier] = None
                supported = False
    if not rejected:
        return answer, ()
    if not supported:
        return None, tuple(rejected)
    try:
        cleaned = CitedAnswer.model_validate(
            {
                "status": answer.status,
                "answer": answer.answer,
                "claims": [{"text": text, "citations": kept} for text, kept in claims],
            }
        )
    except ValidationError:
        return None, tuple(rejected)
    return cleaned, tuple(rejected)


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        generator: Generator,
        *,
        k_retrieve: int,
        k_rerank: int,
        min_rerank_score: float,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._generator = generator
        self._k_retrieve = k_retrieve
        self._k_rerank = k_rerank
        self._min_rerank_score = min_rerank_score

        graph = StateGraph(RagState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("rerank", self._rerank)
        graph.add_node("evidence_check", self._evidence_check)
        graph.add_node("generate", self._generate)
        graph.add_node("validate_citations", self._validate_citations)
        graph.add_node("abstain", self._abstain)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "evidence_check")
        for node, following in (
            ("evidence_check", "generate"),
            ("generate", "validate_citations"),
            ("validate_citations", END),
        ):
            graph.add_conditional_edges(node, _must_abstain, {True: "abstain", False: following})
        graph.add_edge("abstain", END)
        self._graph = graph.compile()

    async def ask(self, question: str) -> RagResult:
        state = await self._graph.ainvoke({"question": question})
        answer: CitedAnswer = state["answer"]
        reason: AbstainReason | None = state.get("abstain_reason")
        if reason is None and answer.status is AnswerStatus.INFO_NOT_FOUND:
            reason = AbstainReason.NOT_IN_SOURCES
        result = RagResult(
            answer=answer,
            context=tuple(state["context"]),
            abstain_reason=reason,
            rejected_citations=state.get("rejected_citations", ()),
            latency_ms=StageLatency(
                retrieve=state["retrieve_ms"],
                rerank=state["rerank_ms"],
                generate=state.get("generate_ms", 0),
            ),
        )
        log.info(
            "question_answered",
            status=answer.status,
            abstain_reason=reason,
            cited_doc_ids=answer.cited_doc_ids,
            latency_ms=result.latency_ms.model_dump(),
        )
        return result

    async def _retrieve(self, state: RagState) -> RagState:
        started = time.perf_counter()
        candidates = await self._retriever.search(state["question"], self._k_retrieve)
        return {"candidates": candidates, "retrieve_ms": _ms_since(started)}

    async def _rerank(self, state: RagState) -> RagState:
        started = time.perf_counter()
        context = await self._reranker.rerank(
            state["question"], state["candidates"], self._k_rerank
        )
        return {"context": context, "rerank_ms": _ms_since(started)}

    async def _evidence_check(self, state: RagState) -> RagState:
        best = max((r.rerank_score or 0 for r in state["context"]), default=0)
        if state["context"] and best >= self._min_rerank_score:
            return {}
        log.info("weak_evidence", top_score=best, minimum=self._min_rerank_score)
        return {"abstain_reason": AbstainReason.WEAK_EVIDENCE}

    async def _generate(self, state: RagState) -> RagState:
        started = time.perf_counter()
        try:
            answer = await self._generator.generate(state["question"], state["context"])
        except InvalidAnswerError as exc:
            log.warning("invalid_answer", error=str(exc))
            return {
                "abstain_reason": AbstainReason.INVALID_OUTPUT,
                "generate_ms": _ms_since(started),
            }
        return {"answer": answer, "generate_ms": _ms_since(started)}

    async def _validate_citations(self, state: RagState) -> RagState:
        answer, rejected = check_citations(state["answer"], state["context"])
        if rejected:
            log.warning("citations_rejected", ids=rejected, answer_kept=answer is not None)
        if answer is None:
            return {
                "rejected_citations": rejected,
                "abstain_reason": AbstainReason.INVALID_CITATIONS,
            }
        return {"answer": answer, "rejected_citations": rejected}

    async def _abstain(self, state: RagState) -> RagState:
        weak = state["abstain_reason"] is AbstainReason.WEAK_EVIDENCE
        text = NOT_FOUND if weak else NOT_SUPPORTED
        return {"answer": CitedAnswer(status=AnswerStatus.INFO_NOT_FOUND, answer=text)}


def _must_abstain(state: RagState) -> bool:
    return "abstain_reason" in state


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
