from pathlib import Path

from docmind.chunk_experiment import GoldQuery, compare_profiles
from docmind.models import ChunkConfig, ParsedDocument, SourceSpan


def test_chunk_experiment_returns_measured_retrieval_metrics(fake_embedder) -> None:
    document = ParsedDocument(
        path=Path("manual.pdf"),
        file_id="b" * 32,
        spans=(
            SourceSpan(
                text="A verified answer about the installation procedure.",
                locator="page 4",
                page_number=4,
            ),
        ),
    )
    query = GoldQuery(
        query="How does installation work?",
        relevant_file="manual.pdf",
        relevant_page=4,
    )

    result = compare_profiles(
        documents=[document],
        queries=[query],
        embedder=fake_embedder,
        top_k=1,
        profiles=[ChunkConfig(name="tiny-test", size=100, overlap=10)],
    )[0]

    assert result.chunk_count == 1
    assert result.hit_at_k == 1.0
    assert result.mrr_at_k == 1.0

