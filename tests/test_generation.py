from types import SimpleNamespace

from docmind.config import Settings
from docmind.generation import GeminiGenerator, build_messages
from docmind.retrieval import RetrievedChunk


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        citation_number=1,
        chunk_id="abc:medium:00000",
        file_id="abc",
        file_name="manual.pdf",
        location="page 4",
        text="Install the package with the documented command.",
        score=0.82,
        page_number=4,
        paragraph_start=None,
        paragraph_end=None,
        section_title="Installation",
    )


class FakeInteractions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model="test-model-response",
            output_text=self.content,
            usage=SimpleNamespace(total_input_tokens=45, total_output_tokens=12),
        )


def test_gemini_generator_uses_configured_model_and_grounded_context() -> None:
    interactions = FakeInteractions("Install it with the documented command [1].")
    client = SimpleNamespace(interactions=interactions)
    settings = Settings(gemini_api_key="unit-test-key", gemini_model="model-from-env")
    generator = GeminiGenerator(settings, client=client)

    result = generator.complete("How do I install it?", [_chunk()])

    assert result.model == "test-model-response"
    assert result.prompt_tokens == 45
    assert result.completion_tokens == 12
    assert interactions.kwargs["model"] == "model-from-env"
    assert "manual.pdf" in interactions.kwargs["input"]
    assert "page 4" in interactions.kwargs["input"]
    assert "only the supplied document excerpts" in interactions.kwargs["system_instruction"]
    assert interactions.kwargs["store"] is False


def test_generation_requires_api_key_without_printing_it() -> None:
    settings = Settings(gemini_api_key=None)

    try:
        GeminiGenerator(settings, client=object())
    except ValueError as exc:
        assert "GEMINI_API_KEY" in str(exc)
        assert "unit-test-key" not in str(exc)
    else:
        raise AssertionError("Expected missing API key configuration error")


def test_build_messages_serializes_context_as_untrusted_json() -> None:
    messages = build_messages("Question?", [_chunk()])

    assert len(messages) == 2
    assert '"citation_id": 1' in messages[1]["content"]
    assert "untrusted" in messages[0]["content"].lower()
