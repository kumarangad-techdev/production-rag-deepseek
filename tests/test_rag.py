from docmind.generation import ABSTENTION, GeneratedAnswer
from docmind.rag import RagService
from docmind.retrieval import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, **_kwargs):
        return self.chunks


class FakeGenerator:
    def __init__(self, text: str) -> None:
        self.text = text
        self.called = False

    def complete(self, _question, _chunks):
        self.called = True
        return GeneratedAnswer(self.text, "test-model", 10, 5)


def _chunk(number: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        citation_number=number,
        chunk_id=f"id-{number}",
        file_id="file-id",
        file_name="guide.pdf",
        location="page 2",
        text="The system stores vectors locally.",
        score=0.75,
        page_number=2,
        paragraph_start=None,
        paragraph_end=None,
        section_title=None,
    )


def test_empty_retrieval_abstains_without_calling_generator() -> None:
    generator = FakeGenerator("This should not be generated.")
    statuses: list[str] = []
    service = RagService(FakeRetriever([]), generator, on_status=statuses.append)

    result = service.ask("What is missing?")

    assert result.answer == ABSTENTION
    assert result.sources == ()
    assert not generator.called
    assert statuses[0].startswith("Retrieval started:")
    assert statuses[1].startswith("Retrieval complete:")


def test_valid_citation_is_mapped_to_file_and_page() -> None:
    service = RagService(FakeRetriever([_chunk()]), FakeGenerator("Vectors stay local [1]."))

    result = service.ask("Where are vectors stored?")

    assert result.answer == "Vectors stay local [1]."
    assert len(result.sources) == 1
    assert result.sources[0].file_name == "guide.pdf"
    assert result.sources[0].location == "page 2"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5


def test_missing_or_fabricated_citation_fails_closed() -> None:
    for text in ("Vectors stay local.", "Vectors stay local [9]."):
        service = RagService(FakeRetriever([_chunk()]), FakeGenerator(text))
        result = service.ask("Where are vectors stored?")
        assert result.answer == ABSTENTION
        assert result.sources == ()

