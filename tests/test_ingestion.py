from pathlib import Path

from docmind.ingestion import ingest_file
from docmind.models import ChunkConfig, DocumentChunk


def test_txt_ingestion_embeds_and_persists_chunks(tmp_path: Path, memory_store, fake_embedder) -> None:
    source = tmp_path / "handbook.txt"
    source.write_text(("DocMind stores document chunks locally.\n\n" * 25), encoding="utf-8")
    profile = ChunkConfig(name="test", size=160, overlap=20)

    result = ingest_file(source, memory_store, fake_embedder, profile)

    assert result.file_name == "handbook.txt"
    assert result.chunk_count > 1
    assert result.qdrant_count == result.chunk_count
    response = memory_store.client.query_points(
        collection_name=memory_store.collection_name,
        query=fake_embedder.embed_documents(["document chunks"])[0],
        limit=1,
        with_payload=True,
    )
    assert response.points[0].payload["file_name"] == "handbook.txt"
    assert response.points[0].payload["text"]


def test_reingest_replaces_old_chunks_for_file(memory_store) -> None:
    original = DocumentChunk(
        point_id="11111111-1111-1111-1111-111111111111",
        chunk_id="doc:small:00000",
        file_id="same-file",
        file_name="notes.txt",
        profile_name="small",
        chunk_index=0,
        text="old chunk",
        page_number=None,
        paragraph_start=1,
        paragraph_end=1,
        section_title=None,
        location="paragraph 1",
    )
    replacement = DocumentChunk(
        point_id="22222222-2222-2222-2222-222222222222",
        chunk_id="doc:medium:00000",
        file_id="same-file",
        file_name="notes.txt",
        profile_name="medium",
        chunk_index=0,
        text="new chunk",
        page_number=None,
        paragraph_start=1,
        paragraph_end=1,
        section_title=None,
        location="paragraph 1",
    )

    memory_store.replace_file_profile([original], [[1.0, 0.0, 0.0, 0.0]])
    memory_store.replace_file_profile([replacement], [[1.0, 0.0, 0.0, 0.0]])

    assert memory_store.count() == 1
    point = memory_store.client.retrieve(
        collection_name=memory_store.collection_name,
        ids=[replacement.point_id],
        with_payload=True,
    )[0]
    assert point.payload["text"] == "new chunk"

