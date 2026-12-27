"""OpenAI and Cohere endpoints that never leave the process, and small test documents."""

import asyncio
import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import httpx
import httpx2
from cohere import AsyncClientV2
from openai import AsyncOpenAI

from enterprise_search.ingestion.embedder import SparseEmbedder, openai_client
from enterprise_search.retrieval.reranker import cohere_client
from enterprise_search.schemas import Chunk, Document, Section, SourceType, document_hash
from enterprise_search.schemas import sha256_text as sha256

DIMENSIONS = 8
CREATED = datetime(2026, 3, 14, 9, 30, tzinfo=UTC)


@lru_cache
def sparse_embedder(average_length: float) -> SparseEmbedder:
    """Shared, because FastEmbed takes half a second to build one. It keeps no state."""
    return SparseEmbedder(average_length)


def fake_vector(text: str) -> list[float]:
    return [1.0 + byte for byte in hashlib.sha256(text.encode()).digest()[:DIMENSIONS]]


class FakeOpenAI:
    """Replies with queued `failures` first, then with embeddings or the next of `answers`.
    Records every request."""

    def __init__(self, failures: Sequence[httpx2.Response] = ()) -> None:
        self.failures = list(failures)
        self.fail_on_text: str | None = None
        self.dimensions = DIMENSIONS
        self.requests: list[list[str]] = []
        self.answers: list[dict[str, Any]] = []
        self.prompts: list[dict[str, Any]] = []
        self.active = self.most_active = 0

    @property
    def texts(self) -> list[str]:
        return [text for request in self.requests for text in request]

    def client(self, max_retries: int = 0) -> AsyncOpenAI:
        transport = httpx2.AsyncClient(transport=httpx2.MockTransport(self._reply))
        return openai_client("test-key", max_retries).with_options(http_client=transport)

    async def _reply(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            self.prompts.append(body)
            return self.failures.pop(0) if self.failures else llm_reply(self.answers.pop(0))
        assert body["model"] == "text-embedding-3-large"
        assert body["dimensions"] == DIMENSIONS
        texts: list[str] = body["input"]
        self.requests.append(texts)
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        for _ in range(5):  # let other requests start
            await asyncio.sleep(0)
        self.active -= 1
        if self.failures:
            return self.failures.pop(0)
        if self.fail_on_text is not None and any(self.fail_on_text in text for text in texts):
            return httpx2.Response(500)
        data = [
            {"object": "embedding", "index": i, "embedding": fake_vector(text)[: self.dimensions]}
            for i, text in enumerate(texts)
        ]
        tokens = sum(len(text.split()) for text in texts)
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": body["model"],
                "data": data[::-1],  # callers must go by index, not by position
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            },
        )


def llm_reply(answer: dict[str, Any] | str) -> httpx2.Response:
    text = answer if isinstance(answer, str) else json.dumps(answer)
    content = {"type": "output_text", "text": text, "annotations": []}
    return httpx2.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "fake",
            "status": "completed",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [content],
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    )


class FakeCohere:
    """Scores documents with `score`, after the queued `failures`."""

    def __init__(self, score: Callable[[str], float], failures: Sequence[int] = ()) -> None:
        self.score = score
        self.failures = list(failures)
        self.requests: list[dict[str, Any]] = []

    def client(self, max_retries: int = 0) -> AsyncClientV2:
        return cohere_client("test-key", max_retries, 5, httpx.MockTransport(self._reply))

    def _reply(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.failures:
            return httpx.Response(self.failures.pop(0), json={"message": "failed"})
        scores = [
            {"index": i, "relevance_score": self.score(text)}
            for i, text in enumerate(body["documents"])
        ]
        scores.sort(key=lambda result: -result["relevance_score"])
        return httpx.Response(200, json={"id": "1", "results": scores[: body["top_n"]]})


def make_chunk(text: str, number: int = 0, tokens: int | None = None) -> Chunk:
    doc_id = f"dsid_{number:032x}"
    return Chunk(
        chunk_id=f"{doc_id}:0",
        doc_id=doc_id,
        source_type=SourceType.SLACK,
        title="Test",
        created_at=CREATED,
        chunk_index=0,
        text=text,
        content_hash=sha256(text),
        token_count=tokens or len(text.split()),
    )


def make_document(
    number: int, *paragraphs: str, title: str = "Runbook", created_at: datetime | None = CREATED
) -> Document:
    sections = (Section(name="content", items=("\n\n".join(paragraphs),)),)
    return Document(
        doc_id=f"dsid_{number:032x}",
        source_type=SourceType.CONFLUENCE,
        title=title,
        sections=sections,
        created_at=created_at,
        source_path=f"{number}.json",
        content_hash=document_hash(title, sections),
    )
