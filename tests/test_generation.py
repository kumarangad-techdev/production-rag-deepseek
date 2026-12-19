from types import SimpleNamespace

from docmind.config import Settings
from docmind.generation import DeepSeekGenerator, build_messages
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


class FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model="test-model-response",
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=45, completion_tokens=12),
        )


def test_deepseek_generator_uses_env_model_and_passes_grounded_context() -> None:
    completions = FakeCompletions("Install it with the documented command [1].")
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    settings = Settings(deepseek_api_key="unit-test-key", deepseek_model="model-from-env")
    generator = DeepSeekGenerator(settings, client=client)

    result = generator.complete("How do I install it?", [_chunk()])

    assert result.model == "test-model-response"
    assert result.prompt_tokens == 45
    assert result.completion_tokens == 12
    assert completions.kwargs["model"] == "model-from-env"
    assert "manual.pdf" in completions.kwargs["messages"][1]["content"]
    assert "page 4" in completions.kwargs["messages"][1]["content"]
    assert "only the supplied document excerpts" in completions.kwargs["messages"][0]["content"]


def test_generation_requires_api_key_and_model_without_printing_them() -> None:
    settings = Settings(deepseek_api_key=None, deepseek_model=None)

    try:
        DeepSeekGenerator(settings, client=object())
    except ValueError as exc:
        assert "DEEPSEEK_API_KEY" in str(exc)
        assert "DEEPSEEK_MODEL" not in str(exc)
    else:
        raise AssertionError("Expected missing API key configuration error")


def test_build_messages_serializes_context_as_untrusted_json() -> None:
    messages = build_messages("Question?", [_chunk()])

    assert len(messages) == 2
    assert '"citation_id": 1' in messages[1]["content"]
    assert "untrusted" in messages[0]["content"].lower()

