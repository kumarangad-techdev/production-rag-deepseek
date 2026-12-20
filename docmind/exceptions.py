"""Application-specific errors with user-readable messages."""


class DocMindError(Exception):
    """Base class for errors that are safe to show in the CLI."""


class DocumentLoadError(DocMindError):
    """Raised when a file cannot be validated or parsed."""


class EmbeddingError(DocMindError):
    """Raised when the local embedding model cannot encode input."""


class RerankingError(DocMindError):
    """Raised when the local cross-encoder cannot rerank candidates."""


class VectorStoreError(DocMindError):
    """Raised for Zilliz/Milvus collection or persistence errors."""


class GenerationError(DocMindError):
    """Raised when a model API request fails or returns an unusable response."""
