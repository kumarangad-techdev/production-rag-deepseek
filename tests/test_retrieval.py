from docmind.models import DocumentChunk
from docmind.retrieval import VectorRetriever


def _chunk(file_id: str, profile: str, page: int) -> DocumentChunk:
    return DocumentChunk(
        point_id=f"00000000-0000-0000-0000-{page:012d}",
        chunk_id=f"{file_id}:{profile}:{page}",
        file_id=file_id,
        file_name="guide.pdf",
        profile_name=profile,
        chunk_index=page,
        text=f"Evidence from page {page}.",
        page_number=page,
        paragraph_start=None,
        paragraph_end=None,
        section_title=None,
        location=f"page {page}",
    )


def test_vector_retriever_filters_to_active_profile(memory_store, fake_embedder) -> None:
    small = _chunk("file-small", "small", 1)
    medium = _chunk("file-medium", "medium", 2)
    vectors = fake_embedder.embed_documents([small.text, medium.text])
    memory_store.replace_file_profile([small, medium], vectors)
    retriever = VectorRetriever(memory_store, fake_embedder)

    results = retriever.retrieve("Which page has evidence?", profile_name="medium", top_k=5)

    assert len(results) == 1
    assert results[0].citation_number == 1
    assert results[0].page_number == 2
    assert results[0].file_name == "guide.pdf"


def test_vector_retriever_returns_empty_for_profile_with_no_chunks(memory_store, fake_embedder) -> None:
    chunk = _chunk("file-medium", "medium", 1)
    memory_store.replace_file_profile([chunk], fake_embedder.embed_documents([chunk.text]))
    retriever = VectorRetriever(memory_store, fake_embedder)

    assert retriever.retrieve("Question", profile_name="large") == []

