"""Local cross-encoder reranking for retrieved document chunks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Sequence

from docmind.exceptions import RerankingError

if TYPE_CHECKING:
    from docmind.retrieval import RetrievedChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 8) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(model_name, device=device, max_length=512)
            self.model_name = model_name
            self.batch_size = batch_size
        except Exception as exc:
            raise RerankingError(
                f"Could not load reranker {model_name!r}: {exc}. "
                "Check network access for the first download and available memory."
            ) from exc

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        try:
            scores = self.model.predict(
                [(query, chunk.text) for chunk in chunks],
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            ranked = [
                replace(chunk, score=float(score))
                for chunk, score in zip(chunks, scores, strict=True)
            ]
            ranked.sort(key=lambda chunk: chunk.score, reverse=True)
            return ranked[:top_k]
        except Exception as exc:
            raise RerankingError(f"Cross-encoder reranking failed: {exc}") from exc
