from pathlib import Path

from docmind.chunking import CHUNK_PROFILES, chunk_document
from docmind.cleaning import clean_text
from docmind.models import ParsedDocument, SourceSpan


def test_clean_text_keeps_paragraphs_and_removes_control_characters() -> None:
    assert clean_text("Hello\x00  world\r\n\r\n\r\nNext\u00ad line") == "Hello world\n\nNext line"


def test_chunker_preserves_page_locations_and_does_not_cross_pdf_pages() -> None:
    text_a = "Alpha evidence. " * 80
    text_b = "Beta evidence. " * 80
    document = ParsedDocument(
        path=Path("guide.pdf"),
        file_id="f" * 32,
        spans=(
            SourceSpan(text=text_a, locator="page 1", page_number=1),
            SourceSpan(text=text_b, locator="page 2", page_number=2),
        ),
    )

    chunks = chunk_document(document, CHUNK_PROFILES[0])

    assert len(chunks) > 2
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    assert all(chunk.location == f"page {chunk.page_number}" for chunk in chunks)
    assert all("Alpha" not in chunk.text or "Beta" not in chunk.text for chunk in chunks)


def test_chunker_emits_all_three_profiles() -> None:
    document = ParsedDocument(
        path=Path("notes.txt"),
        file_id="a" * 32,
        spans=(SourceSpan(text=("One useful sentence. " * 120), locator="paragraph 1", paragraph_number=1),),
    )

    counts = [len(chunk_document(document, profile)) for profile in CHUNK_PROFILES]

    assert counts[0] >= counts[1] >= counts[2]
