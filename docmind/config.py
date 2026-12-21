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
    collection_name: str = "rag_system_hybrid"
    batch_size: int = 16
    max_file_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150
    active_chunk_profile: str = "default"
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 20
    min_relevance_score: float | None = None
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = 0.0
    gemini_max_output_tokens: int = 800
    gemini_timeout_ms: int = 30000

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        settings = cls(
            embedding_model=os.getenv("DOCMIND_EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            device=os.getenv("DOCMIND_DEVICE", "cpu").strip(),
            zilliz_uri=os.getenv("ZILLIZ_URI", "").strip() or None,
            zilliz_token=os.getenv("ZILLIZ_TOKEN", "").strip() or None,
            collection_name=os.getenv("DOCMIND_COLLECTION", "rag_system_hybrid").strip(),
            batch_size=int(os.getenv("DOCMIND_BATCH_SIZE", "16")),
            max_file_mb=int(os.getenv("DOCMIND_MAX_FILE_MB", "25")),
            chunk_size=int(os.getenv("DOCMIND_CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("DOCMIND_CHUNK_OVERLAP", "150")),
            active_chunk_profile=os.getenv("DOCMIND_ACTIVE_CHUNK_PROFILE", "default").strip(),
            retrieval_top_k=int(os.getenv("DOCMIND_RETRIEVAL_TOP_K", "5")),
            retrieval_candidate_k=int(os.getenv("DOCMIND_RETRIEVAL_CANDIDATE_K", "20")),
            min_relevance_score=(
                float(os.environ["DOCMIND_MIN_RELEVANCE_SCORE"])
                if os.getenv("DOCMIND_MIN_RELEVANCE_SCORE", "").strip()
                else None
            ),
            reranker_enabled=os.getenv("DOCMIND_RERANKER_ENABLED", "false").strip().casefold()
            in {"1", "true", "yes", "on"},
            reranker_model=os.getenv(
                "DOCMIND_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ).strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            gemini_temperature=float(os.getenv("GEMINI_TEMPERATURE", "0")),
            gemini_max_output_tokens=int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "800")),
            gemini_timeout_ms=int(os.getenv("GEMINI_TIMEOUT_MS", "30000")),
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
        if self.retrieval_candidate_k < 1:
            raise ValueError("DOCMIND_RETRIEVAL_CANDIDATE_K must be at least 1.")
        if self.reranker_enabled and not self.reranker_model:
            raise ValueError("DOCMIND_RERANKER_MODEL cannot be empty when reranking is enabled.")
        if self.min_relevance_score is not None and not 0 <= self.min_relevance_score <= 1:
            raise ValueError("DOCMIND_MIN_RELEVANCE_SCORE must be between 0 and 1 for hybrid search.")
        if not 0 <= self.gemini_temperature <= 2:
            raise ValueError("GEMINI_TEMPERATURE must be between 0 and 2.")
        if self.gemini_max_output_tokens < 1:
            raise ValueError("GEMINI_MAX_OUTPUT_TOKENS must be at least 1.")
        if self.gemini_timeout_ms < 1000:
            raise ValueError("GEMINI_TIMEOUT_MS must be at least 1000.")

    def validate_for_generation(self) -> None:
        if not self.gemini_api_key:
            raise ValueError("Set GEMINI_API_KEY in your local .env file; never put it in source code.")
        if not self.gemini_model:
            raise ValueError("GEMINI_MODEL cannot be empty.")

