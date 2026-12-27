"""The whole online path over HTTP: only OpenAI and Cohere are replaced."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from enterprise_search.api import main
from enterprise_search.api.main import Service, create_app
from enterprise_search.config import Settings
from enterprise_search.graph.generator import AnswerGenerator
from enterprise_search.graph.rag_graph import RagPipeline
from enterprise_search.retrieval.reranker import CohereReranker
from tests.fakes import FakeCohere, FakeOpenAI
from tests.test_retrieval import CHUNKS, filled_client, make_store

DISK = CHUNKS[1]
QUESTION = {"question": "What does ZX81 mean?"}


class Backend:
    def __init__(self) -> None:
        self.openai = FakeOpenAI()
        self.cohere = FakeCohere(lambda text: 0.9 if "ZX81" in text else 0.05)

    @asynccontextmanager
    async def service(self) -> AsyncIterator[Service]:
        store = make_store(await filled_client(CHUNKS), self.openai)
        yield Service(
            RagPipeline(
                store,
                CohereReranker(self.cohere.client(), "rerank-v4.0-pro"),
                AnswerGenerator(self.openai.client(), "some-model", 500),
                k_retrieve=50,
                k_rerank=8,
                min_rerank_score=0.2,
            ),
            store,
        )

    def will_answer(self, *chunk_ids: str) -> None:
        citations = [{"chunk_id": c, "doc_id": c.split(":")[0]} for c in chunk_ids]
        claim = {"text": "ZX81 means the disk is full.", "citations": citations}
        self.openai.answers = [
            {"status": "answered", "answer": "The disk is full.", "claims": [claim]}
        ]


@pytest.fixture
def backend() -> Backend:
    return Backend()


@pytest.fixture
def api(backend: Backend) -> Iterator[TestClient]:
    with TestClient(create_app(backend.service)) as client:
        yield client


def test_health(api: TestClient) -> None:
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "indexed_chunks": 3}


def test_query_returns_a_cited_answer(api: TestClient, backend: Backend) -> None:
    backend.will_answer(DISK.chunk_id, DISK.chunk_id)
    response = api.post("/query", json=QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The disk is full."
    assert (body["status"], body["abstained"], body["abstain_reason"]) == ("answered", False, None)
    assert body["citations"] == [
        {
            "chunk_id": DISK.chunk_id,
            "doc_id": DISK.doc_id,
            "source_type": "slack",
            "title": "Test",
            "created_at": "2026-03-14T09:30:00Z",
        }
    ]
    latency = body["latency_ms"]
    assert set(latency) == {"retrieve", "rerank", "generate", "total"}
    assert all(latency[stage] > 0 for stage in latency)
    assert latency["total"] >= latency["retrieve"] + latency["rerank"] + latency["generate"] - 0.2


def test_query_abstains_on_weak_evidence(api: TestClient, backend: Backend) -> None:
    backend.cohere.score = lambda text: 0.05
    body = api.post("/query", json=QUESTION).json()
    assert (body["abstained"], body["abstain_reason"]) == (True, "weak_evidence")
    assert body["status"] == "info_not_found"
    assert body["citations"] == []
    assert body["latency_ms"]["generate"] == 0
    assert backend.openai.prompts == []


def test_query_does_not_return_a_hallucinated_citation(api: TestClient, backend: Backend) -> None:
    fake = f"{DISK.doc_id}:99"
    backend.will_answer(fake)
    body = api.post("/query", json=QUESTION).json()
    assert (body["abstained"], body["abstain_reason"]) == (True, "invalid_citations")
    assert body["citations"] == body["claims"] == []
    assert body["rejected_citations"] == [f"{fake} | {DISK.doc_id}"]
    assert "disk" not in body["answer"]


@pytest.mark.parametrize("question", ["", " \n", "\u200b", "x" * 2001])
def test_bad_questions_are_refused_before_any_call(
    api: TestClient, backend: Backend, question: str
) -> None:
    assert api.post("/query", json={"question": question}).status_code == 422
    assert backend.openai.requests == []


@pytest.mark.parametrize("failing", ["openai", "cohere"])
def test_upstream_failures_are_503_without_details(
    api: TestClient, backend: Backend, failing: str
) -> None:
    if failing == "openai":
        backend.openai.failures = [httpx2.Response(401, json={"error": {"message": "key sk-1"}})]
    else:
        backend.cohere.failures = [503]
    response = api.post("/query", json=QUESTION)
    assert response.status_code == 503
    assert "upstream" in response.json()["detail"]
    assert "sk-1" not in response.text


def test_startup_needs_both_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, openai_api_key=None)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "configure_logging", lambda level: None)
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"), TestClient(create_app()):
        pass
