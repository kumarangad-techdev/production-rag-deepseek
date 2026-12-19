"""Recursive, overlap-aware chunking with source location preservation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from docmind.models import ChunkConfig, DocumentChunk, ParsedDocument, SourceSpan


CHUNK_PROFILES = (
    ChunkConfig(name="small", size=600, overlap=90),
    ChunkConfig(name="medium", size=1000, overlap=150),
    ChunkConfig(name="large", size=1400, overlap=210),
)

_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ": ", " ")


@dataclass(frozen=True)
class _SpanRange:
    span: SourceSpan
    start: int
    end: int


def _split_end(text: str, start: int, limit: int, minimum_end: int) -> int:
    """Prefer paragraph, line, sentence, then word boundaries, like recursive splitting."""
    for separator in _SEPARATORS:
        boundary = text.rfind(separator, minimum_end, limit)
        if boundary >= 0:
            end = boundary + len(separator)
            if end > start:
                return end
    return limit


def _chunks_for_text(text: str, config: ChunkConfig) -> list[tuple[int, int, str]]:
    config.validate()
    result: list[tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        limit = min(start + config.size, len(text))
        end = limit
        if limit < len(text):
            minimum_end = start + max(1, int(config.size * 0.55))
            end = _split_end(text, start, limit, minimum_end)
        raw = text[start:end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        actual_start = start + leading
        actual_end = end - trailing
        chunk_text = text[actual_start:actual_end]
        if chunk_text:
            result.append((actual_start, actual_end, chunk_text))
        if end >= len(text):
            break
        next_start = max(start + 1, end - config.overlap)
        start = next_start
    return result


def _groups(document: ParsedDocument) -> list[list[SourceSpan]]:
    """PDF chunks stay within a page; DOCX/TXT chunks may span adjacent blocks."""
    if not document.spans:
        return []
    if all(span.page_number is None for span in document.spans):
        return [list(document.spans)]

    groups: list[list[SourceSpan]] = []
    current_page: int | None = None
    current: list[SourceSpan] = []
    for span in document.spans:
        if current and span.page_number != current_page:
            groups.append(current)
            current = []
        current_page = span.page_number
        current.append(span)
    if current:
        groups.append(current)
    return groups


def chunk_document(document: ParsedDocument, config: ChunkConfig) -> list[DocumentChunk]:
    config.validate()
    chunks: list[DocumentChunk] = []

    for group in _groups(document):
        combined = "\n\n".join(span.text for span in group)
        ranges: list[_SpanRange] = []
        cursor = 0
        for index, span in enumerate(group):
            if index:
                cursor += 2  # The joining separator is two newlines.
            start = cursor
            cursor += len(span.text)
            ranges.append(_SpanRange(span=span, start=start, end=cursor))

        for start, end, text in _chunks_for_text(combined, config):
            matching = [item.span for item in ranges if item.start < end and item.end > start]
            if not matching:
                continue
            pages = {span.page_number for span in matching if span.page_number is not None}
            page_number = next(iter(pages)) if len(pages) == 1 else None
            paragraph_numbers = [
                span.paragraph_number for span in matching if span.paragraph_number is not None
            ]
            paragraph_start = min(paragraph_numbers) if paragraph_numbers else None
            paragraph_end = max(paragraph_numbers) if paragraph_numbers else None
            sections = [span.section_title for span in matching if span.section_title]
            locations = list(dict.fromkeys(span.locator for span in matching))
            if page_number is not None:
                location = f"page {page_number}"
            elif paragraph_start is not None and paragraph_end is not None:
                location = (
                    f"paragraph {paragraph_start}"
                    if paragraph_start == paragraph_end
                    else f"paragraphs {paragraph_start}-{paragraph_end}"
                )
                table_locations = [item for item in locations if item.startswith("table ")]
                if table_locations:
                    location += "; " + ", ".join(table_locations)
            else:
                location = "; ".join(locations[:3]) or "document text"

            chunk_index = len(chunks)
            stable_key = f"{document.file_id}:{config.name}:{chunk_index}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))
            chunks.append(
                DocumentChunk(
                    point_id=point_id,
                    chunk_id=f"{document.file_id[:12]}:{config.name}:{chunk_index:05d}",
                    file_id=document.file_id,
                    file_name=document.file_name,
                    profile_name=config.name,
                    chunk_index=chunk_index,
                    text=text,
                    page_number=page_number,
                    paragraph_start=paragraph_start,
                    paragraph_end=paragraph_end,
                    section_title=sections[0] if sections else None,
                    location=location,
                )
            )
    return chunks

