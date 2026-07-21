"""TF-IDF embedder implementation."""

import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    """TF-IDF based text embedder.

    Uses scikit-learn's TfidfVectorizer for offline embedding generation.
    """

    def __init__(self, max_features: int = 384) -> None:
        """Initialize TF-IDF embedder.

        Args:
            max_features: Maximum vocabulary size, which also determines the
                output vector dimension (padded with zeros if the fitted
                vocabulary is smaller). Larger values reduce vocabulary
                collisions on bigger corpora at the cost of a wider vector
                column. Changing this value changes the vector dimension, so
                switching it on an existing database requires a reset
                (see `reset-db --recreate`).
        """
        self._vectorizer: TfidfVectorizer | None = None
        self._dimension: int = max_features

    @property
    def dimension(self) -> int:
        """Dimension of the embedding vectors."""
        return self._dimension

    def fit(self, documents) -> None:
        """Fit the TF-IDF vectorizer on a corpus.

        Args:
            documents: Iterable of text documents to fit on (list, generator, etc.)
        """
        self._vectorizer = TfidfVectorizer(max_features=self._dimension, stop_words="english")
        self._vectorizer.fit(documents)

    def embed(self, text: str) -> list[float]:
        """Embed text using the fitted TF-IDF vectorizer.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the TF-IDF embedding.
            Guaranteed to be exactly self._dimension length (padded with zeros if needed).

        Raises:
            RuntimeError: If embedder not fitted
        """
        if self._vectorizer is None:
            raise RuntimeError("Embedder not fitted. Call fit() first.")

        vector = self._vectorizer.transform([text]).toarray()[0].tolist()

        # Pad with zeros if the vocabulary is smaller than the target dimension
        if len(vector) < self._dimension:
            vector.extend([0.0] * (self._dimension - len(vector)))

        return vector

    def save(self, path: Path) -> None:
        """Save the fitted vectorizer to disk.

        Args:
            path: Path where to save the embedder

        Raises:
            RuntimeError: If embedder not fitted
        """
        if self._vectorizer is None:
            raise RuntimeError("Embedder not fitted. Call fit() first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "TfidfEmbedder":
        """Load a fitted TF-IDF embedder from disk.

        Args:
            path: Path to the saved embedder

        Returns:
            Loaded TfidfEmbedder instance

        Raises:
            FileNotFoundError: If embedder file not found
        """
        if not path.exists():
            raise FileNotFoundError(f"Embedder file not found: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
