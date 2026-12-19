"""Page-aware PDF and block-aware DOCX/TXT parsers."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from docmind.cleaning import clean_text
from docmind.exceptions import DocumentLoadError
from docmind.models import ParsedDocument, SourceSpan


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _file_id(path: Path) -> str:
    """Stable local ID for a path, so re-ingesting a changed file replaces old points."""
    normalized = os.path.normcase(str(path.resolve())).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def _parse_pdf(path: Path) -> list[SourceSpan]:
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:  # pypdf may raise for unsupported encryption.
                raise DocumentLoadError(f"Encrypted PDF is not supported: {path.name}") from exc
            if not decrypted:
                raise DocumentLoadError(f"Password-protected PDF is not supported: {path.name}")

        spans: list[SourceSpan] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text(extraction_mode="layout") or ""
            except TypeError:
                # Compatibility fallback for pypdf releases without extraction_mode.
                page_text = page.extract_text() or ""
            text = clean_text(page_text)
            if text:
                spans.append(
                    SourceSpan(text=text, locator=f"page {page_number}", page_number=page_number)
                )
        return spans
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Could not parse PDF {path.name}: {exc}") from exc


def _parse_docx(path: Path) -> list[SourceSpan]:
    try:
        document = Document(str(path))
        spans: list[SourceSpan] = []
        current_heading: str | None = None
        paragraph_number = 0
        table_number = 0

        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                paragraph_number += 1
                text = clean_text(block.text)
                if not text:
                    continue
                style_name = block.style.name if block.style is not None else ""
                if style_name.lower().startswith("heading"):
                    current_heading = text
                spans.append(
                    SourceSpan(
                        text=text,
                        locator=f"paragraph {paragraph_number}",
                        paragraph_number=paragraph_number,
                        section_title=current_heading,
                    )
                )
            elif isinstance(block, Table):
                table_number += 1
                for row_number, row in enumerate(block.rows, start=1):
                    cells = [clean_text(cell.text) for cell in row.cells]
                    row_text = clean_text(" | ".join(cell for cell in cells if cell))
                    if row_text:
                        spans.append(
                            SourceSpan(
                                text=row_text,
                                locator=f"table {table_number}, row {row_number}",
                                section_title=current_heading,
                            )
                        )
        return spans
    except Exception as exc:
        raise DocumentLoadError(f"Could not parse DOCX {path.name}: {exc}") from exc


def _parse_txt(path: Path) -> list[SourceSpan]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Many Windows-created TXT files use the Windows-1252 code page.
        text = raw.decode("cp1252")
    text = clean_text(text)
    paragraphs = [clean_text(item) for item in re.split(r"\n\s*\n", text)]
    return [
        SourceSpan(text=paragraph, locator=f"paragraph {number}", paragraph_number=number)
        for number, paragraph in enumerate(paragraphs, start=1)
        if paragraph
    ]


def parse_document(path: str | Path, max_file_mb: int = 25) -> ParsedDocument:
    path = Path(path).expanduser()
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File does not exist or is not a file: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(f"Unsupported file type {suffix or '(no extension)'}. Use: {supported}")
    size_bytes = path.stat().st_size
    max_bytes = max_file_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise DocumentLoadError(
            f"{path.name} is {size_bytes / (1024 * 1024):.1f} MB; limit is {max_file_mb} MB."
        )
    if size_bytes == 0:
        raise DocumentLoadError(f"File is empty: {path.name}")

    if suffix == ".pdf":
        spans = _parse_pdf(path)
    elif suffix == ".docx":
        spans = _parse_docx(path)
    else:
        try:
            spans = _parse_txt(path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not read TXT {path.name}: {exc}") from exc

    if not spans:
        raise DocumentLoadError(
            f"No selectable text found in {path.name}. Scanned PDFs need OCR, which is not part of Phase 1."
        )
    return ParsedDocument(path=path.resolve(), file_id=_file_id(path), spans=tuple(spans))

