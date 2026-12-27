"""Application settings, loaded from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # An empty `OPENAI_API_KEY=` line must read as "not set", not as an empty key.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    openai_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None

    data_dir: Path = Path("data")
    slice_size: int = Field(default=2000, gt=0)
    slice_seed: int = 13
    embedding_model: str = "text-embedding-3-large"  # also selects the chunker's tokenizer
    chunk_max_tokens: int = Field(default=512, ge=128, le=8191)  # 8191: OpenAI input limit
    chunk_overlap_tokens: int = Field(default=64, ge=0)

    embedding_dimensions: int = Field(default=3072, ge=1, le=3072)
    embedding_usd_per_million_tokens: float = Field(default=0.13, ge=0)
    embedding_batch_tokens: int = Field(default=50_000, gt=0, le=300_000)  # OpenAI request limit
    embedding_batch_size: int = Field(default=256, gt=0, le=2048)  # OpenAI request limit
    embedding_concurrency: int = Field(default=4, gt=0)
    embedding_max_retries: int = Field(default=10, ge=0)  # rides out a one-minute rate limit
    bm25_average_length: float = Field(default=204, gt=0)  # terms per chunk, measured on the slice

    qdrant_url: str | None = None  # unset: embedded Qdrant stored in `qdrant_path`
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "chunks"

    k_retrieve: int = Field(default=50, gt=0, le=1000)  # 1000: Cohere's advised maximum
    k_rerank: int = Field(default=8, gt=0)
    rerank_model: str = "rerank-v4.0-pro"
    # Abstain below this rerank score. A placeholder: Cohere scores have no universal cut-off, so
    # calibrate it on the eval set. It is low because the generator can still abstain by itself.
    min_rerank_score: float = Field(default=0.2, ge=0, le=1)
    generation_model: str = "gpt-6.2-sol"
    generation_max_output_tokens: int = Field(default=8000, gt=0)  # includes reasoning tokens
    query_max_retries: int = Field(default=3, ge=0)  # per upstream call, while a user waits
    query_timeout_seconds: float = Field(default=60, gt=0)  # per attempt

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def corpus_archive(self) -> Path:
        return self.data_dir / "raw" / "corpus.tar.gz"

    @property
    def corpus_commit_file(self) -> Path:
        return self.data_dir / "raw" / "COMMIT"

    @property
    def questions_file(self) -> Path:
        return self.data_dir / "questions.jsonl"

    @property
    def slice_file(self) -> Path:
        return self.data_dir / "slices" / "dev.jsonl"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def embedding_cache_file(self) -> Path:
        return self.data_dir / "embeddings.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
