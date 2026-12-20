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
    zilliz_uri: str | None = None
    zilliz_token: str | None = None
    collection_name: str = "rag_system"
    batch_size: int = 16
    max_file_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150
    active_chunk_profile: str = "default"
    retrieval_top_k: int = 5
    min_relevance_score: float | None = None
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.8-flash"
    gemini_temperature: float = 0.0
    gemini_max_output_tokens: int = 800

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        settings = cls(
            embedding_model=os.getenv("DOCMIND_EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            device=os.getenv("DOCMIND_DEVICE", "cpu").strip(),
            zilliz_uri=os.getenv("ZILLIZ_URI", "").strip() or None,
            zilliz_token=os.getenv("ZILLIZ_TOKEN", "").strip() or None,
            collection_name=os.getenv("DOCMIND_COLLECTION", "rag_system").strip(),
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
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
            gemini_temperature=float(os.getenv("GEMINI_TEMPERATURE", "0")),
            gemini_max_output_tokens=int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "800")),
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
        if not 0 <= self.gemini_temperature <= 2:
            raise ValueError("GEMINI_TEMPERATURE must be between 0 and 2.")
        if self.gemini_max_output_tokens < 1:
            raise ValueError("GEMINI_MAX_OUTPUT_TOKENS must be at least 1.")

    def validate_for_generation(self) -> None:
        if not self.gemini_api_key:
            raise ValueError("Set GEMINI_API_KEY in your local .env file; never put it in source code.")
        if not self.gemini_model:
            raise ValueError("GEMINI_MODEL cannot be empty.")

