"""Local Sentence Transformers embeddings; no hosted embedding API is used."""

from __future__ import annotations

from typing import Protocol, Sequence

from docmind.exceptions import EmbeddingError


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self.model = SentenceTransformer(
                    model_name,
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                self.model = SentenceTransformer(model_name, device=device)
            get_dimension = getattr(self.model, "get_embedding_dimension", None)
            if not callable(get_dimension):
                # Compatibility with Sentence Transformers releases before the rename.
                get_dimension = self.model.get_sentence_embedding_dimension
            dimension = get_dimension()
            if dimension is None:
                raise EmbeddingError(f"Could not read embedding dimension for {model_name}.")
            self._dimension = int(dimension)
            self.batch_size = batch_size
            self.model_name = model_name.casefold()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load local embedding model {model_name!r}: {exc}. "
                "Check internet access for the first model download, disk space, and PyTorch install."
            ) from exc

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            max_length = getattr(self.model, "max_seq_length", None)
            tokenizer = getattr(self.model, "tokenizer", None)
            if max_length and tokenizer is not None:
                too_long: list[int] = []
                for index, text in enumerate(texts):
                    token_ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
                    if len(token_ids) > max_length:
                        too_long.append(index)
                if too_long:
                    raise EmbeddingError(
                        f"{len(too_long)} chunk(s) exceed model max_seq_length={max_length}. "
                        "Use smaller chunks or a model with a longer context window."
                    )

            vectors = self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return [[float(value) for value in row] for row in vectors.tolist()]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Local embedding failed: {exc}") from exc

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        # BGE English v1.5 recommends this retrieval instruction for queries.
        # BGE-M3 explicitly does not require an instruction prefix.
        if "bge-small-en-v1.5" in self.model_name:
            instruction = "Represent this sentence for searching relevant passages: "
            texts = [instruction + text for text in texts]
        return self.embed_documents(texts)

