from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence

import pytest
from qdrant_client import QdrantClient

from docmind.vector_store import VectorStore


class FakeEmbedder:
    """Small deterministic vectors for unit tests; no model download is needed."""

    dimension = 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = [float(digest[index]) + 1.0 for index in range(4)]
            norm = sum(value * value for value in values) ** 0.5
            vectors.append([value / norm for value in values])
        return vectors

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def memory_store() -> Iterator[VectorStore]:
    client = QdrantClient(location=":memory:")
    store = VectorStore(collection_name="test_chunks", client=client)
    yield store
    client.close()

