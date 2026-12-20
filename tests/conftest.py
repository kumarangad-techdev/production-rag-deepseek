from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence

import pytest


class FakeEmbedder:
    """Small deterministic vectors for unit tests; no model download is needed."""

    dimension = 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = [float(digest[index]) + 1.0 for index in range(4)]
            norm = math.sqrt(sum(value * value for value in values))
            vectors.append([value / norm for value in values])
        return vectors

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class MemoryVectorStore:
    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        self.rows: list[tuple[dict[str, object], list[float]]] = []

    def collection_exists(self) -> bool:
        return bool(self.rows)

    def replace_file_profile(self, chunks, vectors, batch_size: int = 128) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one embedding vector.")
        if not chunks:
            return 0
        file_id = chunks[0].file_id
        self.rows = [row for row in self.rows if row[0].get("file_id") != file_id]
        self.rows.extend(
            (chunk.to_payload(), list(vector))
            for chunk, vector in zip(chunks, vectors, strict=True)
        )
        return len(chunks)

    def search(self, vector, *, profile_name, top_k, min_score=None):
        query_norm = math.sqrt(sum(value * value for value in vector))
        matches = []
        for payload, candidate in self.rows:
            if payload.get("profile_name") != profile_name:
                continue
            candidate_norm = math.sqrt(sum(value * value for value in candidate))
            if not query_norm or not candidate_norm:
                score = 0.0
            else:
                score = sum(a * b for a, b in zip(vector, candidate, strict=True)) / (
                    query_norm * candidate_norm
                )
            if min_score is None or score >= min_score:
                matches.append((payload, score))
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches[:top_k]

    def count(self) -> int:
        return len(self.rows)

    def close(self) -> None:
        pass


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def memory_store() -> Iterator[MemoryVectorStore]:
    yield MemoryVectorStore(collection_name="test_chunks")
