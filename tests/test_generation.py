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


def test_generation_retries_transient_service_errors(monkeypatch) -> None:
    attempts = 0

    class ServiceUnavailable(Exception):
        code = 503

    class TransientInteractions:
        def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ServiceUnavailable("temporarily unavailable")
            return SimpleNamespace(
                model="test-model-response",
                output_text="Retry succeeded [1].",
                usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=4),
            )

    monkeypatch.setattr("docmind.generation.time.sleep", lambda _: None)
    client = SimpleNamespace(interactions=TransientInteractions())
    settings = Settings(gemini_api_key="unit-test-key", gemini_model="model-from-env")

    result = GeminiGenerator(settings, client=client).complete("Question?", [_chunk()])

    assert attempts == 2
    assert result.text == "Retry succeeded [1]."


def test_generation_reports_api_timeout_clearly() -> None:
    class APITimeoutError(Exception):
        pass

    class TimeoutInteractions:
        def create(self, **kwargs):
            raise APITimeoutError("request timed out")

    client = SimpleNamespace(interactions=TimeoutInteractions())
    settings = Settings(
        gemini_api_key="unit-test-key",
        gemini_model="model-from-env",
        gemini_timeout_ms=30000,
    )

    try:
        GeminiGenerator(settings, client=client).complete("Question?", [_chunk()])
    except Exception as exc:
        assert "timed out after 30s" in str(exc)
    else:
        raise AssertionError("Expected timeout error.")


def test_complete_stream_uses_non_streaming_timeout_bounded_request() -> None:
    interactions = FakeInteractions("A brief answer [1].")
    client = SimpleNamespace(interactions=interactions)
    settings = Settings(gemini_api_key="unit-test-key", gemini_model="model-from-env")
    streamed: list[str] = []

    result = GeminiGenerator(settings, client=client).complete_stream(
        "Question?", [_chunk()], streamed.append
    )

    assert result.text == "A brief answer [1]."
    assert streamed == ["A brief answer [1]."]
    assert interactions.kwargs.get("stream") is None


def test_build_messages_serializes_context_as_untrusted_json() -> None:
    messages = build_messages("Question?", [_chunk()])

    assert len(messages) == 2
    assert '"citation_id": 1' in messages[1]["content"]
    assert "untrusted" in messages[0]["content"].lower()
