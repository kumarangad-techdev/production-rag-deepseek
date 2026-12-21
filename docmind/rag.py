"""Basic vector RAG orchestration and citation validation."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from docmind.generation import ABSTENTION, GeneratedAnswer
from docmind.retrieval import RetrievedChunk, VectorRetriever


@dataclass(frozen=True)
class SourceReference:
    citation_number: int
    file_name: str
    location: str
    chunk_id: str
    score: float


@dataclass(frozen=True)
class RagResponse:
    answer: str
    sources: tuple[SourceReference, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    model: str | None
    prompt_tokens: int
    completion_tokens: int
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class Generator(Protocol):
    def complete(self, question: str, chunks: Sequence[RetrievedChunk]) -> GeneratedAnswer: ...

    def complete_stream(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        on_text: Callable[[str], None],
    ) -> GeneratedAnswer: ...


def validate_citations(
    answer: str,
    chunks: Sequence[RetrievedChunk],
) -> tuple[str, tuple[SourceReference, ...]]:
    normalized = answer.strip()
    if not normalized:
        return ABSTENTION, ()
    if normalized.casefold().rstrip(" .!।") == ABSTENTION.casefold().rstrip(" .!।"):
        return ABSTENTION, ()

    by_number = {chunk.citation_number: chunk for chunk in chunks}
    cited_numbers = [int(value) for value in re.findall(r"\[(\d+)\]", normalized)]
    if not cited_numbers or any(number not in by_number for number in cited_numbers):
        # Fail closed when the model omitted citations or invented a source ID.
        return ABSTENTION, ()

    references: list[SourceReference] = []
    seen: set[int] = set()
    for number in cited_numbers:
        if number in seen:
            continue
        seen.add(number)
        chunk = by_number[number]
        references.append(
            SourceReference(
                citation_number=number,
                file_name=chunk.file_name,
                location=chunk.location,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
            )
        )
    return normalized, tuple(references)


class RagService:
    def __init__(
        self,
        retriever: VectorRetriever,
        generator: Generator,
        *,
        profile_name: str = "default",
        top_k: int = 5,
        min_score: float | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.profile_name = profile_name
        self.top_k = top_k
        self.min_score = min_score
        self.on_status = on_status

    def _status(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

    def ask(
        self,
        question: str,
        on_text: Callable[[str], None] | None = None,
    ) -> RagResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        total_start = time.perf_counter()
        self._status("Retrieval started: embedding query and searching Zilliz.")
        retrieval_start = total_start
        chunks = self.retriever.retrieve(
            question,
            profile_name=self.profile_name,
            top_k=self.top_k,
            min_score=self.min_score,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        self._status(f"Retrieval complete: {len(chunks)} chunk(s) in {retrieval_ms:.0f} ms.")
        if not chunks:
            return RagResponse(
                answer=ABSTENTION,
                sources=(),
                retrieved_chunks=(),
                model=None,
                prompt_tokens=0,
                completion_tokens=0,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=(time.perf_counter() - total_start) * 1000,
            )

        self._status("Gemini generation started.")
        generation_start = time.perf_counter()
        stream_complete = getattr(self.generator, "complete_stream", None)
        if on_text is not None and callable(stream_complete):
            generated = stream_complete(question, chunks, on_text)
        else:
            generated = self.generator.complete(question, chunks)
            if on_text is not None and generated.text:
                on_text(generated.text)
        generation_ms = (time.perf_counter() - generation_start) * 1000
        self._status(f"Gemini generation complete in {generation_ms:.0f} ms.")
        answer, sources = validate_citations(generated.text, chunks)
        return RagResponse(
            answer=answer,
            sources=sources,
            retrieved_chunks=tuple(chunks),
            model=generated.model,
            prompt_tokens=generated.prompt_tokens,
            completion_tokens=generated.completion_tokens,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=(time.perf_counter() - total_start) * 1000,
        )

