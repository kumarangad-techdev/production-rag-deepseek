"""Run a labelled RAGAS evaluation against the configured DocMind collection."""

from __future__ import annotations

import asyncio
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docmind.config import Settings
from docmind.embeddings import SentenceTransformerEmbedder
from docmind.exceptions import DocMindError
from docmind.generation import GeminiGenerator
from docmind.rag import RagService
from docmind.reranking import CrossEncoderReranker
from docmind.retrieval import VectorRetriever
from docmind.vector_store import VectorStore


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    reference: str
    relevant_snippet: str


class _RagasEmbedder:
    """Adapt DocMind's loaded local embedder to RAGAS's embedding interface."""

    def __init__(self, embedder: SentenceTransformerEmbedder) -> None:
        from ragas.embeddings import BaseRagasEmbedding

        class Adapter(BaseRagasEmbedding):
            def __init__(self, wrapped: SentenceTransformerEmbedder) -> None:
                super().__init__()
                self.wrapped = wrapped

            def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                return self.wrapped.embed_documents([text])[0]

            async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                return (await asyncio.to_thread(self.wrapped.embed_documents, [text]))[0]

            def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                return self.wrapped.embed_documents(texts)

            async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                return await asyncio.to_thread(self.wrapped.embed_documents, texts)

        self.adapter = Adapter(embedder)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.adapter, name)


def load_cases(path: str | Path) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DocMindError(f"Invalid JSON in evaluation file at line {line_number}: {exc.msg}.") from exc
        question = data.get("question")
        reference = data.get("reference")
        relevant_snippet = data.get("relevant_snippet")
        if not all(isinstance(value, str) and value.strip() for value in (question, reference, relevant_snippet)):
            raise DocMindError(
                f"Evaluation line {line_number} needs non-empty question, reference, and relevant_snippet fields."
            )
        cases.append(EvaluationCase(question.strip(), reference.strip(), relevant_snippet.strip()))
    if not cases:
        raise DocMindError(f"Evaluation file has no questions: {path}")
    return cases


def _score_value(result: Any) -> float:
    value = getattr(result, "value", result)
    return float(value)


def _is_rate_limit_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        description = f"{type(current).__name__} {current}".casefold()
        if "rate limit" in description or "ratelimit" in description or "429" in description:
            return True
        current = current.__cause__ or current.__context__
    return False


def run_ragas_evaluation(
    settings: Settings,
    queries_path: str | Path,
    output_path: str | Path,
    max_samples: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Evaluate answer and retrieval quality, then save per-question CSV results."""
    try:
        from openai import OpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    except ImportError as exc:
        raise DocMindError(
            "RAGAS dependencies are missing. Install the project requirements, then retry evaluation."
        ) from exc

    settings.validate_for_generation()
    cases = load_cases(queries_path)
    if max_samples is not None:
        if max_samples < 1:
            raise DocMindError("RAGAS sample limit must be at least 1.")
        cases = cases[:max_samples]
    client = OpenAI(
        api_key=settings.gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    evaluator_llm = llm_factory(
        settings.gemini_model,
        provider="openai",
        client=client,
        adapter="instructor",
    )
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        device=settings.device,
        batch_size=settings.batch_size,
    )
    evaluator_embeddings = _RagasEmbedder(embedder).adapter
    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "response_relevancy": AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
    }
    reranker = (
        CrossEncoderReranker(settings.reranker_model, settings.device)
        if settings.reranker_enabled
        else None
    )
    store = VectorStore(settings.collection_name, uri=settings.zilliz_uri, token=settings.zilliz_token)
    generator = GeminiGenerator(settings)
    service = RagService(
        retriever=VectorRetriever(
            store,
            embedder,
            reranker=reranker,
            candidate_k=settings.retrieval_candidate_k,
        ),
        generator=generator,
        profile_name=settings.active_chunk_profile,
        top_k=settings.retrieval_top_k,
        min_score=settings.min_relevance_score,
    )

    rows: list[dict[str, object]] = []
    try:
        for index, case in enumerate(cases, start=1):
            print(f"Evaluating {index}/{len(cases)}: {case.question}", flush=True)
            response = service.ask(case.question)
            contexts = [chunk.text for chunk in response.retrieved_chunks]
            retrieval_hit = any(case.relevant_snippet.casefold() in context.casefold() for context in contexts)
            metric_inputs = {
                "faithfulness": {
                    "user_input": case.question,
                    "response": response.answer,
                    "retrieved_contexts": contexts,
                },
                "response_relevancy": {
                    "user_input": case.question,
                    "response": response.answer,
                },
                "context_precision": {
                    "user_input": case.question,
                    "reference": case.reference,
                    "retrieved_contexts": contexts,
                },
                "context_recall": {
                    "user_input": case.question,
                    "retrieved_contexts": contexts,
                    "reference": case.reference,
                },
            }
            row: dict[str, object] = {
                "question": case.question,
                "response": response.answer,
                "reference": case.reference,
                "retrieval_hit": retrieval_hit,
                "source_count": len(response.sources),
            }
            for metric_name, metric in metrics.items():
                for attempt in range(3):
                    try:
                        row[metric_name] = _score_value(metric.score(**metric_inputs[metric_name]))
                        break
                    except Exception as exc:
                        if not _is_rate_limit_error(exc) or attempt == 2:
                            raise DocMindError(
                                f"RAGAS {metric_name} failed for benchmark question {index} "
                                f"({type(exc).__name__}). Check Gemini quota, network, and evaluator model access."
                            ) from exc
                        delay = 20 * (attempt + 1)
                        print(
                            f"Gemini rate limit during {metric_name}; retrying in {delay}s "
                            f"({attempt + 1}/2).",
                            flush=True,
                        )
                        time.sleep(delay)
            rows.append(row)
    finally:
        generator.close()
        store.close()
        client.close()

    metric_names = [*metrics, "retrieval_hit"]
    averages = {
        name: sum(float(row[name]) for row in rows) / len(rows)
        for name in metric_names
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows, averages
