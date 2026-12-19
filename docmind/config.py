"""Configuration loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "BAAI/bge-m3"
    device: str = "cpu"
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    collection_name: str = "docmind_chunks"
    batch_size: int = 16
    max_file_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150
    active_chunk_profile: str = "default"
    retrieval_top_k: int = 5
    min_relevance_score: float | None = None
    deepseek_api_key: str | None = None
    deepseek_model: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_temperature: float = 0.0
    deepseek_max_tokens: int = 800
    deepseek_max_retries: int = 2
    deepseek_timeout_s: float = 60.0
    deepseek_thinking: str = "disabled"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        def path_setting(name: str, default: Path) -> Path:
            raw = Path(os.getenv(name, str(default)))
            return raw if raw.is_absolute() else PROJECT_ROOT / raw

        settings = cls(
            embedding_model=os.getenv("DOCMIND_EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            device=os.getenv("DOCMIND_DEVICE", "cpu").strip(),
            qdrant_path=path_setting("DOCMIND_QDRANT_PATH", PROJECT_ROOT / "data" / "qdrant"),
            collection_name=os.getenv("DOCMIND_COLLECTION", "docmind_chunks").strip(),
            batch_size=int(os.getenv("DOCMIND_BATCH_SIZE", "16")),
            max_file_mb=int(os.getenv("DOCMIND_MAX_FILE_MB", "25")),
            chunk_size=int(os.getenv("DOCMIND_CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("DOCMIND_CHUNK_OVERLAP", "150")),
            active_chunk_profile=os.getenv("DOCMIND_ACTIVE_CHUNK_PROFILE", "default").strip(),
            retrieval_top_k=int(os.getenv("DOCMIND_RETRIEVAL_TOP_K", "5")),
            min_relevance_score=(
                float(os.environ["DOCMIND_MIN_RELEVANCE_SCORE"])
                if os.getenv("DOCMIND_MIN_RELEVANCE_SCORE", "").strip()
                else None
            ),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip() or None,
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "").strip() or None,
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/"),
            deepseek_temperature=float(os.getenv("DEEPSEEK_TEMPERATURE", "0")),
            deepseek_max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", "800")),
            deepseek_max_retries=int(os.getenv("DEEPSEEK_MAX_RETRIES", "2")),
            deepseek_timeout_s=float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60")),
            deepseek_thinking=os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.embedding_model:
            raise ValueError("DOCMIND_EMBEDDING_MODEL cannot be empty.")
        if not self.collection_name:
            raise ValueError("DOCMIND_COLLECTION cannot be empty.")
        if not self.active_chunk_profile:
            raise ValueError("DOCMIND_ACTIVE_CHUNK_PROFILE cannot be empty.")
        if self.batch_size < 1:
            raise ValueError("DOCMIND_BATCH_SIZE must be at least 1.")
        if self.max_file_mb < 1:
            raise ValueError("DOCMIND_MAX_FILE_MB must be at least 1.")
        if self.chunk_size < 100:
            raise ValueError("DOCMIND_CHUNK_SIZE must be at least 100 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("DOCMIND_CHUNK_OVERLAP must be >= 0 and less than chunk size.")
        if self.retrieval_top_k < 1:
            raise ValueError("DOCMIND_RETRIEVAL_TOP_K must be at least 1.")
        if self.min_relevance_score is not None and not -1 <= self.min_relevance_score <= 1:
            raise ValueError("DOCMIND_MIN_RELEVANCE_SCORE must be between -1 and 1 for cosine similarity.")
        if not self.deepseek_base_url.startswith("https://"):
            raise ValueError("DEEPSEEK_BASE_URL must use HTTPS.")
        if not 0 <= self.deepseek_temperature <= 2:
            raise ValueError("DEEPSEEK_TEMPERATURE must be between 0 and 2.")
        if self.deepseek_max_tokens < 1:
            raise ValueError("DEEPSEEK_MAX_TOKENS must be at least 1.")
        if self.deepseek_max_retries < 0:
            raise ValueError("DEEPSEEK_MAX_RETRIES cannot be negative.")
        if self.deepseek_timeout_s <= 0:
            raise ValueError("DEEPSEEK_TIMEOUT_SECONDS must be positive.")
        if self.deepseek_thinking not in {"enabled", "disabled"}:
            raise ValueError("DEEPSEEK_THINKING must be 'enabled' or 'disabled'.")

    def validate_for_generation(self) -> None:
        if not self.deepseek_api_key:
            raise ValueError("Set DEEPSEEK_API_KEY in your local .env file; never put it in source code.")
        if not self.deepseek_model:
            raise ValueError("Set DEEPSEEK_MODEL in .env to a currently supported API model name.")

