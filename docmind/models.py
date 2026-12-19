"""Typed records shared by the ingestion and indexing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceSpan:
    text: str
    locator: str
    page_number: int | None = None
    paragraph_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    path: Path
    file_id: str
    spans: tuple[SourceSpan, ...]

    @property
    def file_name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class ChunkConfig:
    name: str
    size: int
    overlap: int

    def validate(self) -> None:
        if self.size < 100:
            raise ValueError("Chunk size must be at least 100 characters.")
        if not 0 <= self.overlap < self.size:
            raise ValueError("Chunk overlap must be >= 0 and less than chunk size.")


@dataclass(frozen=True)
class DocumentChunk:
    point_id: str
    chunk_id: str
    file_id: str
    file_name: str
    profile_name: str
    chunk_index: int
    text: str
    page_number: int | None
    paragraph_start: int | None
    paragraph_end: int | None
    section_title: str | None
    location: str

    def to_payload(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "file_name": self.file_name,
            "profile_name": self.profile_name,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "page_number": self.page_number,
            "paragraph_start": self.paragraph_start,
            "paragraph_end": self.paragraph_end,
            "section_title": self.section_title,
            "location": self.location,
        }

