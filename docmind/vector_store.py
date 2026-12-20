"""Zilliz Cloud vector storage using PyMilvus."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from docmind.exceptions import VectorStoreError
from docmind.models import DocumentChunk


TEXT_FIELD_MAX_BYTES = 10000


class VectorStore:
    def __init__(
        self,
        collection_name: str,
        *,
        uri: str | None = None,
        token: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._owns_client = client is None
        self._vector_dimension: int | None = None
        self._has_sparse_vector = False
        try:
            if client is not None:
                self.client = client
            else:
                if not uri or not token:
                    raise ValueError("Set ZILLIZ_URI and ZILLIZ_TOKEN in the local .env file.")
                from pymilvus import MilvusClient

                self.client = MilvusClient(uri=uri, token=token)
            if self.collection_exists():
                self._vector_dimension = self._read_vector_dimension()
                self._has_sparse_vector = self._read_sparse_vector_support()
                self.client.load_collection(collection_name=self.collection_name)
        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError(
                f"Could not connect to Zilliz collection {collection_name!r} ({type(exc).__name__})."
            ) from exc

    def collection_exists(self) -> bool:
        try:
            return bool(self.client.has_collection(collection_name=self.collection_name))
        except Exception as exc:
            raise VectorStoreError(f"Could not check Zilliz collection ({type(exc).__name__}).") from exc

    def _read_vector_dimension(self) -> int:
        try:
            description = self.client.describe_collection(collection_name=self.collection_name)
            for field in description.get("fields", []):
                if field.get("name") == "vector":
                    return int(field.get("params", {}).get("dim", 0))
        except Exception as exc:
            raise VectorStoreError(f"Could not read collection schema ({type(exc).__name__}).") from exc
        raise VectorStoreError(
            f"Collection {self.collection_name!r} has no FLOAT_VECTOR field named 'vector'."
        )

    def _read_sparse_vector_support(self) -> bool:
        try:
            description = self.client.describe_collection(collection_name=self.collection_name)
            return any(
                field.get("name") == "sparse_vector"
                and field.get("type") in {"SPARSE_FLOAT_VECTOR", 104}
                for field in description.get("fields", [])
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not inspect hybrid-search schema ({type(exc).__name__}).") from exc

    def ensure_collection(self, embedding_dimension: int) -> None:
        if embedding_dimension < 1:
            raise ValueError("Embedding vectors must have at least one dimension.")
        try:
            if not self.collection_exists():
                from pymilvus import DataType, Function, FunctionType

                schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
                schema.add_field("primary_key", DataType.INT64, is_primary=True, auto_id=False)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=embedding_dimension)
                schema.add_field(
                    "text",
                    DataType.VARCHAR,
                    max_length=10000,
                    enable_analyzer=True,
                )
                schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
                schema.add_field("source", DataType.VARCHAR, max_length=10000, nullable=True)
                schema.add_field("json", DataType.JSON, nullable=True)
                schema.add_function(
                    Function(
                        name="text_bm25",
                        function_type=FunctionType.BM25,
                        input_field_names=["text"],
                        output_field_names=["sparse_vector"],
                    )
                )
                index_params = self.client.prepare_index_params()
                index_params.add_index(
                    field_name="vector",
                    index_type="AUTOINDEX",
                    metric_type="COSINE",
                )
                index_params.add_index(
                    field_name="sparse_vector",
                    index_type="SPARSE_INVERTED_INDEX",
                    metric_type="BM25",
                    params={"inverted_index_algo": "DAAT_MAXSCORE"},
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                    index_params=index_params,
                )
                self.client.load_collection(collection_name=self.collection_name)
            self._vector_dimension = self._read_vector_dimension()
            self._has_sparse_vector = self._read_sparse_vector_support()
            if not self._has_sparse_vector:
                raise VectorStoreError(
                    f"Collection {self.collection_name!r} has no BM25 sparse_vector field. "
                    "Use a new hybrid collection and re-ingest documents."
                )
            if embedding_dimension > self._vector_dimension:
                raise VectorStoreError(
                    f"Collection {self.collection_name!r} stores {self._vector_dimension}-dimensional vectors, "
                    f"but the embedder produces {embedding_dimension}. Choose a collection with at least "
                    f"{embedding_dimension} dimensions."
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Could not prepare Zilliz collection ({type(exc).__name__}).") from exc

    def _fit_vector(self, vector: Sequence[float]) -> list[float]:
        if self._vector_dimension is None:
            self.ensure_collection(len(vector))
        assert self._vector_dimension is not None
        if len(vector) > self._vector_dimension:
            raise VectorStoreError(
                f"Embedding has {len(vector)} dimensions, exceeding collection size {self._vector_dimension}."
            )
        # Appending zeros preserves dot products and cosine similarity for all vectors
        # generated by the same embedder, while fitting the existing 1536-D schema.
        return [float(value) for value in vector] + [0.0] * (self._vector_dimension - len(vector))

    @staticmethod
    def _primary_key(point_id: str) -> int:
        digest = hashlib.sha256(point_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    @staticmethod
    def _fit_text(text: str, max_bytes: int = TEXT_FIELD_MAX_BYTES) -> str:
        encoded = text.encode("utf-8")
        if len(encoded) <= max_bytes:
            return text
        return encoded[:max_bytes].decode("utf-8", errors="ignore")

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
        file_id = chunks[0].file_id
        expression = f'json["file_id"] == "{file_id}"'
        try:
            if self.collection_exists():
                self.client.delete(collection_name=self.collection_name, filter=expression)
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_vectors = vectors[start : start + batch_size]
                rows = [
                    {
                        "primary_key": self._primary_key(chunk.point_id),
                        "vector": self._fit_vector(vector),
                        "text": self._fit_text(chunk.text),
                        "source": chunk.file_name,
                        "json": chunk.to_payload(),
                    }
                    for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
                ]
                self.client.upsert(collection_name=self.collection_name, data=rows)
            return len(chunks)
        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError(f"Could not write chunks to Zilliz ({type(exc).__name__}).") from exc

    def hybrid_search(
        self,
        query_text: str,
        vector: Sequence[float],
        *,
        profile_name: str,
        top_k: int,
        min_score: float | None = None,
    ) -> list[tuple[dict[str, object], float]]:
        if not self.collection_exists():
            return []
        self.ensure_collection(len(vector))
        safe_profile = profile_name.replace("\\", "\\\\").replace('"', '\\"')
        expression = f'json["profile_name"] == "{safe_profile}"'
        try:
            from pymilvus import AnnSearchRequest, RRFRanker

            dense_request = AnnSearchRequest(
                data=[self._fit_vector(vector)],
                anns_field="vector",
                param={"metric_type": "COSINE", "params": {}},
                limit=top_k,
                filter=expression,
            )
            sparse_request = AnnSearchRequest(
                data=[query_text],
                anns_field="sparse_vector",
                param={"metric_type": "BM25", "params": {}},
                limit=top_k,
                filter=expression,
            )
            results = self.client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_request, sparse_request],
                ranker=RRFRanker(k=60),
                limit=top_k,
                output_fields=["json"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Zilliz hybrid search failed ({type(exc).__name__}).") from exc

        matches: list[tuple[dict[str, object], float]] = []
        for hit in (results[0] if results else []):
            entity = hit.get("entity") or {}
            payload = entity.get("json") or {}
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    continue
            if not isinstance(payload, dict):
                continue
            score = float(hit.get("distance", 0.0))
            if min_score is None or score >= min_score:
                matches.append((payload, score))
        return matches

    def search(
        self,
        vector: Sequence[float],
        *,
        profile_name: str,
        top_k: int,
        min_score: float | None = None,
    ) -> list[tuple[dict[str, object], float]]:
        if not self.collection_exists():
            return []
        self.ensure_collection(len(vector))
        safe_profile = profile_name.replace("\\", "\\\\").replace('"', '\\"')
        expression = f'json["profile_name"] == "{safe_profile}"'
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                data=[self._fit_vector(vector)],
                anns_field="vector",
                filter=expression,
                limit=top_k,
                output_fields=["json"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
        except Exception as exc:
            raise VectorStoreError(f"Zilliz search failed ({type(exc).__name__}).") from exc

        matches: list[tuple[dict[str, object], float]] = []
        for hit in (results[0] if results else []):
            entity = hit.get("entity") or {}
            payload = entity.get("json") or {}
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    continue
            if not isinstance(payload, dict):
                continue
            score = float(hit.get("distance", 0.0))
            if min_score is None or score >= min_score:
                matches.append((payload, score))
        return matches

    def count(self) -> int:
        try:
            if not self.collection_exists():
                return 0
            # Zilliz's row_count statistic can lag behind recent writes. The
            # count(*) query reflects rows that are already visible to search.
            result = self.client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["count(*)"],
            )
            if not result:
                return 0
            return int(result[0].get("count(*)", 0))
        except Exception as exc:
            raise VectorStoreError(f"Could not count Zilliz rows ({type(exc).__name__}).") from exc

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
