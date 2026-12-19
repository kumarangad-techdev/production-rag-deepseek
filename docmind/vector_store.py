"""Qdrant local persistent vector store."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient, models

from docmind.exceptions import VectorStoreError
from docmind.models import DocumentChunk


class VectorStore:
    def __init__(
        self,
        collection_name: str,
        path: Path | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._owns_client = client is None
        try:
            if client is not None:
                self.client = client
            elif path is not None:
                path.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(path))
            else:
                raise ValueError("Provide a Qdrant local path or an existing client.")
        except Exception as exc:
            raise VectorStoreError(f"Could not open local Qdrant storage: {exc}") from exc

    def ensure_collection(self, vector_size: int) -> None:
        try:
            if self.client.collection_exists(self.collection_name):
                info = self.client.get_collection(self.collection_name)
                existing_size = info.config.params.vectors.size
                if existing_size != vector_size:
                    raise VectorStoreError(
                        f"Collection {self.collection_name!r} has vector size {existing_size}; "
                        f"the selected embedding model produces {vector_size}. "
                        "Use a new collection name or clear the local index before changing models."
                    )
                return
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Could not create/check Qdrant collection: {exc}") from exc

    def replace_file_profile(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        batch_size: int = 128,
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one embedding vector.")
        if not chunks:
            return 0
        self.ensure_collection(len(vectors[0]))
        first = chunks[0]
        try:
            # Keep one active chunk profile per file in the persistent collection.
            # Chunk-profile experiments use a separate in-memory collection.
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="file_id", match=models.MatchValue(value=first.file_id)
                        )
                    ]
                )
            )
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_vectors = vectors[start : start + batch_size]
                points = [
                    models.PointStruct(
                        id=chunk.point_id,
                        vector=list(vector),
                        payload=chunk.to_payload(),
                    )
                    for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
                ]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )
            return len(chunks)
        except Exception as exc:
            raise VectorStoreError(f"Could not write chunks to Qdrant: {exc}") from exc

    def count(self) -> int:
        try:
            if not self.client.collection_exists(self.collection_name):
                return 0
            return int(self.client.count(collection_name=self.collection_name, exact=True).count)
        except Exception as exc:
            raise VectorStoreError(f"Could not count Qdrant points: {exc}") from exc

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

