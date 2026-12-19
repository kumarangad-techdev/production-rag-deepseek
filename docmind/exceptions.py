"""Application-specific errors with user-readable messages."""


class DocMindError(Exception):
    """Base class for errors that are safe to show in the CLI."""


class DocumentLoadError(DocMindError):
    """Raised when a file cannot be validated or parsed."""


class EmbeddingError(DocMindError):
    """Raised when the local embedding model cannot encode input."""


class VectorStoreError(DocMindError):
    """Raised for Qdrant collection or persistence errors."""


class DeepSeekError(DocMindError):
    """Raised when the DeepSeek request fails or returns an unusable response."""
