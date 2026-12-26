# AGENTS.md — Enterprise Search (Project 2)

## Mission & Mindset
Build a production-grade Enterprise Search & Q&A system over `EnterpriseRAG-Bench` (~500k synthetic internal docs, ~500 questions). Every answer must be grounded in retrieved sources with enforced citations—or explicitly abstain. Treat this as a regulated-environment system (finserv/banking/healthcare): zero silent hallucinations, deterministic provenance, and auditable pipelines.

## Architecture Principles
- **Two decoupled pipelines + one eval gate:**
  1. Offline ingestion (`loader -> clean/normalize -> source-aware chunker -> SHA-256 dedup -> dense + sparse embed -> Qdrant upsert`).
  2. Online query (`FastAPI -> LangGraph -> Qdrant hybrid search -> Cohere Rerank -> citation-enforced generation / abstention`).
  3. Evaluation harness (`evals/run_eval.py`) driving every parameter change.
- **Vertical slice first:** Never ingest 500k docs on day one. Prove the full loop end-to-end on a stratified slice (~500–2,000 docs) before scaling.
- **Separate recall from precision:** Hybrid search (dense + sparse/RRF) maximizes recall; cross-encoder reranking sharpens precision before the LLM sees context.

## Tech Stack (Locked)
- **Language/Packaging:** Python 3.11+, `pyproject.toml`, `src/enterprise_search/` layout.
- **Validation & Config:** Pydantic v2 (`schemas.py`, `config.py` via `pydantic-settings`).
- **Embeddings:** OpenAI `text-embedding-3-large` (dense) + sparse BM25/FastEmbed vectors.
- **Vector DB:** Qdrant (hybrid dense + sparse search with RRF, metadata payload filtering).
- **Reranker:** Cohere Rerank 4.0 Pro.
- **Orchestration:** LangGraph (explicit state graph; deterministic branching for abstain/conflict).
- **Serving:** FastAPI (`/query`, `/health`) packaged in Docker for Google Cloud Run.
- **Observability:** Arize Phoenix tracing (retrieval scores, rerank deltas, prompts, latency, token cost).

## Hard Engineering Standards
- **Typed contracts everywhere:** All inputs/outputs (`Document`, `Chunk`, `RetrievedChunk`, `Citation`, `CitedAnswer`) must be Pydantic models. Never pass untyped dicts across module boundaries.
- **Idempotency & cost control:** Hash normalized doc/chunk content with SHA-256. Never re-embed or re-upsert unchanged content. Persist ingestion state so crashed runs resume cleanly.
- **API resilience:** Wrap OpenAI and Cohere calls with exponential backoff + jitter for HTTP `429` and transient `5xx` errors, plus bounded concurrency and token/batch size caps.
- **Source-aware chunking:** Do not apply one blind character splitter to everything. Preserve metadata (`doc_id`, `source_type`, `title`, `created_at`, `chunk_index`, `content_hash`) on every chunk.
- **Enforced citations & abstention:**
  - Every factual claim must map to a valid `chunk_id` / `doc_id` returned in the current retrieval set.
  - Validate citation IDs programmatically post-generation (reject or strip fabricated IDs).
  - Explicitly support **abstaining** (`Info Not Found`) and **surfacing contradictions** (`Conflicting Info`)—never silently pick one source when docs disagree.
- **Secrets & hygiene:** Never hardcode API keys, endpoints, or tokens. Load from `.env` (gitignored) via `config.py`. Use structured logging (`structlog` or stdlib JSON) with request IDs—no raw `print()` in `src/`.

## Repository Layout
```text
src/enterprise_search/
  config.py          # Pydantic Settings
  schemas.py         # Core domain contracts
  ingestion/         # loader.py, chunker.py, embedder.py, indexer.py
  retrieval/         # qdrant_store.py, reranker.py
  graph/             # rag_graph.py
  api/               # main.py
evals/               # dataset.py, run_eval.py
tests/               # Unit tests (mocked APIs) + integration smoke tests