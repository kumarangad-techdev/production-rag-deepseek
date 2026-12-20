"""Compare real chunk profiles against manually labelled source locations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from docmind.chunking import CHUNK_PROFILES, chunk_document
from docmind.embeddings import Embedder
from docmind.exceptions import DocMindError
from docmind.loaders import SUPPORTED_EXTENSIONS, parse_document
from docmind.models import ChunkConfig, DocumentChunk, ParsedDocument


@dataclass(frozen=True)
class GoldQuery:
    query: str
    relevant_file: str
    relevant_page: int | None = None
    relevant_paragraph: int | None = None
    relevant_location: str | None = None


@dataclass(frozen=True)
class ProfileResult:
    profile: str
    chunk_count: int
    mean_chars: float
    hit_at_k: float
    mrr_at_k: float


def load_gold_queries(path: str | Path) -> list[GoldQuery]:
    queries: list[GoldQuery] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DocMindError(f"Could not read labelled query file {path}: {exc}") from exc
    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            value = json.loads(line)
            query = GoldQuery(
                query=str(value["query"]).strip(),
                relevant_file=str(value["relevant_file"]).strip(),
                relevant_page=(int(value["relevant_page"]) if value.get("relevant_page") is not None else None),
                relevant_paragraph=(
                    int(value["relevant_paragraph"])
                    if value.get("relevant_paragraph") is not None
                    else None
                ),
                relevant_location=(
                    str(value["relevant_location"]).strip()
                    if value.get("relevant_location") is not None
                    else None
                ),
            )
            if not query.query or not query.relevant_file:
                raise ValueError("query and relevant_file must be non-empty")
            queries.append(query)
        except Exception as exc:
            raise DocMindError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    if not queries:
        raise DocMindError(f"No labelled queries found in {path}.")
    return queries


def collect_documents(paths: Sequence[str | Path], max_file_mb: int = 25) -> list[ParsedDocument]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if path.is_dir():
            files.extend(
                item for item in sorted(path.rglob("*"))
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif path.is_file():
            files.append(path)
        else:
            raise DocMindError(f"Input does not exist: {path}")
    unique = list(dict.fromkeys(path.resolve() for path in files))
    if not unique:
        raise DocMindError("No supported PDF, DOCX, or TXT files found.")
    return [parse_document(path, max_file_mb=max_file_mb) for path in unique]


def compare_profiles(
    documents: Sequence[ParsedDocument],
    queries: Sequence[GoldQuery],
    embedder: Embedder,
    top_k: int = 5,
    profiles: Sequence[ChunkConfig] = CHUNK_PROFILES,
) -> list[ProfileResult]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    results: list[ProfileResult] = []
    query_vectors = embedder.embed_queries([query.query for query in queries])

    for profile in profiles:
        chunks = [chunk for document in documents for chunk in chunk_document(document, profile)]
        if not chunks:
            raise DocMindError(f"No chunks were created for profile {profile.name}.")
        vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        reciprocal_ranks: list[float] = []
        hits = 0
        for gold, query_vector in zip(queries, query_vectors, strict=True):
            ranked = sorted(
                zip(chunks, vectors, strict=True),
                key=lambda item: _cosine_similarity(item[1], query_vector),
                reverse=True,
            )[:top_k]
            rank = next(
                (rank for rank, (chunk, _) in enumerate(ranked, 1) if _is_relevant_chunk(chunk, gold)),
                None,
            )
            if rank is None:
                reciprocal_ranks.append(0.0)
            else:
                hits += 1
                reciprocal_ranks.append(1.0 / rank)
        results.append(
            ProfileResult(
                profile=profile.name,
                chunk_count=len(chunks),
                mean_chars=sum(len(chunk.text) for chunk in chunks) / len(chunks),
                hit_at_k=hits / len(queries),
                mrr_at_k=sum(reciprocal_ranks) / len(queries),
            )
        )
    return results


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Query and document embeddings must have the same dimension.")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _is_relevant_chunk(chunk: DocumentChunk, gold: GoldQuery) -> bool:
    if chunk.file_name.casefold() != gold.relevant_file.casefold():
        return False
    if gold.relevant_page is not None and chunk.page_number != gold.relevant_page:
        return False
    if gold.relevant_paragraph is not None:
        start = chunk.paragraph_start
        end = chunk.paragraph_end
        if not isinstance(start, int) or not isinstance(end, int):
            return False
        if not start <= gold.relevant_paragraph <= end:
            return False
    if gold.relevant_location is not None:
        if gold.relevant_location.casefold() not in chunk.location.casefold():
            return False
    return True

