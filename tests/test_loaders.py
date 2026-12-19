from pathlib import Path

from docx import Document

from docmind import loaders
from docmind.exceptions import DocumentLoadError
from docmind.loaders import parse_document


def test_txt_loader_preserves_paragraph_locations(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")

    parsed = parse_document(path)

    assert [span.paragraph_number for span in parsed.spans] == [1, 2]
    assert [span.text for span in parsed.spans] == ["First paragraph.", "Second paragraph."]


def test_txt_loader_falls_back_to_windows_1252(tmp_path: Path) -> None:
    path = tmp_path / "legacy.txt"
    path.write_bytes("caf\xe9".encode("latin-1"))

    parsed = parse_document(path)

    assert parsed.spans[0].text == "café"


def test_docx_loader_keeps_heading_paragraph_and_table(tmp_path: Path) -> None:
    path = tmp_path / "guide.docx"
    document = Document()
    document.add_heading("Installation", level=1)
    document.add_paragraph("Install the package before use.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Command"
    table.cell(0, 1).text = "python -m pip install"
    document.save(path)

    parsed = parse_document(path)

    assert any(span.section_title == "Installation" for span in parsed.spans)
    assert any("Install the package" in span.text for span in parsed.spans)
    assert any("python -m pip install" in span.text for span in parsed.spans)
    assert any(span.locator.startswith("table 1") for span in parsed.spans)


def test_pdf_loader_preserves_one_based_page_number(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "manual.pdf"
    path.write_bytes(b"test pdf placeholder")

    class FakePage:
        def __init__(self, value: str) -> None:
            self.value = value

        def extract_text(self, extraction_mode: str = "layout") -> str:
            return self.value

    class FakeReader:
        is_encrypted = False
        pages = [FakePage("Page one text"), FakePage("Page two text")]

    monkeypatch.setattr(loaders, "PdfReader", lambda *_args, **_kwargs: FakeReader())

    parsed = parse_document(path)

    assert [span.page_number for span in parsed.spans] == [1, 2]
    assert parsed.spans[1].locator == "page 2"


def test_unsupported_file_type_has_actionable_error(tmp_path: Path) -> None:
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"not supported in phase one")

    try:
        parse_document(path)
    except DocumentLoadError as exc:
        assert "Unsupported file type" in str(exc)
    else:
        raise AssertionError("Expected unsupported file type error")

