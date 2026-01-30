"""Base protocol for embedding models."""

from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    """Protocol for text embedding models.

    All embedder implementations must follow this interface.
    """

    @property
    def dimension(self) -> int:
        """Dimension of the embedding vectors."""
        ...

    def fit(self, documents: list[str]) -> None:
        """Fit the embedder on a corpus of documents.

        Args:
            documents: List of text documents to fit on
        """
        ...

    def embed(self, text: str) -> list[float]:
        """Embed a single text to a vector.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding (dimension matches self.dimension)
        """
        ...

    def save(self, path: Path) -> None:
        """Save the fitted embedder to disk.

        Args:
            path: Path where to save the embedder
        """
        ...

    @classmethod
    def load(cls, path: Path) -> "Embedder":
        """Load a fitted embedder from disk.

        Args:
            path: Path to the saved embedder

        Returns:
            Loaded Embedder instance

        Raises:
            FileNotFoundError: If embedder file not found
            Exception: If deserialization fails
        """
        ...
