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


@lru_cache
def get_settings() -> Settings:
    return Settings()
