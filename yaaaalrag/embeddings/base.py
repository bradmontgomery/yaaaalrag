"""Base protocol for embedding models."""

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """Turns text into vectors.

    Embedders backed by a pretrained model (sbert, Ollama) work as soon as they're created.
    TF-IDF has to be fitted on the whole corpus first, and is saved next to the index.
    """

    @property
    def dimension(self) -> int:
        """Length of the vectors. May load or call the model to find out."""
        ...

    @property
    def fingerprint(self) -> str:
        """Identifies the vector space. Vectors are comparable only if their fingerprints are equal."""
        ...

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts, returning one vector per text in the same order."""
        ...
