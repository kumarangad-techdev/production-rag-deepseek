"""Phase 2 vector-only retrieval from the active Qdrant chunk profile."""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import models

from docmind.embeddings import Embedder
from docmind.exceptions import DocMindError, VectorStoreError
from docmind.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    citation_number: int
    chunk_id: str
    file_id: str
    file_name: str
    location: str
    text: str
    score: float
    page_number: int | None
    paragraph_start: int | None
    paragraph_end: int | None
    section_title: str | None


class VectorRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        *,
        profile_name: str = "default",
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            raise ValueError("Question cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        try:
            if not self.store.client.collection_exists(self.store.collection_name):
                raise DocMindError("No vector index found. Ingest at least one document first.")
            vector = self.embedder.embed_queries([query])[0]
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="profile_name", match=models.MatchValue(value=profile_name)
                    )
                ]
            )
            result = self.store.client.query_points(
                collection_name=self.store.collection_name,
                query=vector,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=min_score,
                with_payload=True,
            )
        except DocMindError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Vector retrieval failed: {exc}") from exc

        chunks: list[RetrievedChunk] = []
        for point in result.points:
            payload = point.payload or {}
            text = payload.get("text")
            file_name = payload.get("file_name")
            if not isinstance(text, str) or not isinstance(file_name, str):
                continue
            page_number = payload.get("page_number")
            paragraph_start = payload.get("paragraph_start")
            paragraph_end = payload.get("paragraph_end")
            section_title = payload.get("section_title")
            chunks.append(
                RetrievedChunk(
                    citation_number=len(chunks) + 1,
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    file_id=str(payload.get("file_id", "")),
                    file_name=file_name,
                    location=str(payload.get("location", "document text")),
                    text=text,
                    score=float(point.score),
                    page_number=page_number if isinstance(page_number, int) else None,
                    paragraph_start=(paragraph_start if isinstance(paragraph_start, int) else None),
                    paragraph_end=(paragraph_end if isinstance(paragraph_end, int) else None),
                    section_title=section_title if isinstance(section_title, str) else None,
                )
            )
        return chunks

