"""Connect parsers, chunking, local embeddings, and Zilliz persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from docmind.chunking import chunk_document
from docmind.embeddings import Embedder
from docmind.loaders import parse_document
from docmind.models import ChunkConfig, DocumentChunk
from docmind.vector_store import VectorStore


@dataclass(frozen=True)
class IngestionResult:
    file_name: str
    file_id: str
    profile_name: str
    source_blocks: int
    chunk_count: int
    collection_count: int


def ingest_file(
    path: str | Path,
    store: VectorStore,
    embedder: Embedder,
    profile: ChunkConfig,
    max_file_mb: int = 25,
    batch_size: int = 128,
) -> IngestionResult:
    document = parse_document(path, max_file_mb=max_file_mb)
    chunks = chunk_document(document, profile)
    if not chunks:
        raise ValueError(f"No chunks were created for {document.file_name}.")
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    store.replace_file_profile(chunks, vectors, batch_size=batch_size)
    return IngestionResult(
        file_name=document.file_name,
        file_id=document.file_id,
        profile_name=profile.name,
        source_blocks=len(document.spans),
        chunk_count=len(chunks),
        collection_count=store.count(),
    )


def make_chunks(path: str | Path, profile: ChunkConfig, max_file_mb: int = 25) -> list[DocumentChunk]:
    """Parse and chunk a file without downloading/loading the embedding model."""
    document = parse_document(path, max_file_mb=max_file_mb)
    return chunk_document(document, profile)

