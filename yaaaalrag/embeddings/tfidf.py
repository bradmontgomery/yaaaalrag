"""TF-IDF embedder implementation."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from yaaaalrag.errors import IndexNotReadyError, IngestError
from yaaaalrag.files import atomic_write_text

FORMAT = "yaaaalrag-tfidf-1"


class TfidfEmbedder:
    """Keyword-based embedder using scikit-learn's TfidfVectorizer.

    The vocabulary and word weights depend on the whole corpus, so refitting on changed
    documents produces a new vector space and every document must be embedded again.
    """

    def __init__(self, max_features: int = 384) -> None:
        """Create an unfitted embedder.

        Args:
            max_features: Maximum vocabulary size, which is also the vector dimension. Vectors
                are padded with zeros if the vocabulary is smaller. Larger values cause fewer
                collisions on bigger corpora, but changing it means rebuilding the index.
        """
        self._dimension = max_features
        self._vectorizer: TfidfVectorizer | None = None
        self._fingerprint: str | None = None

    @property
    def dimension(self) -> int:
        """Length of the vectors."""
        return self._dimension

    @property
    def fingerprint(self) -> str:
        """Hash of the fitted vocabulary and word weights."""
        if self._fingerprint is None:
            content = json.dumps(self._state(), sort_keys=True)
            self._fingerprint = f"tfidf:{hashlib.sha256(content.encode()).hexdigest()}"
        return self._fingerprint

    def fit(self, documents: Iterable[str]) -> None:
        """Learn the vocabulary and word weights from every document in the corpus.

        Raises:
            IngestError: If the documents contain no usable words
        """
        vectorizer = TfidfVectorizer(max_features=self._dimension, stop_words="english")
        try:
            vectorizer.fit(documents)
        except ValueError as e:
            if "empty vocabulary" not in str(e):
                raise
            raise IngestError("The documents contain no words to index (only common words or symbols).") from e
        self._vectorizer = vectorizer
        self._fingerprint = None

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts. A text with no known words gives an all-zero vector."""
        if not texts:
            return []
        matrix = self._fitted().transform(texts).toarray()
        padding = self._dimension - matrix.shape[1]
        return np.pad(matrix, ((0, 0), (0, padding))).tolist()

    def save(self, path: Path) -> None:
        """Save the fitted state as JSON, replacing any existing file atomically."""
        atomic_write_text(path, json.dumps(self._state()))

    @classmethod
    def load(cls, path: Path) -> "TfidfEmbedder":
        """Load a fitted embedder.

        Versions before 0.7 stored a pickle here. Unpickling can run arbitrary code, so those
        files are rejected rather than read.

        Raises:
            IndexNotReadyError: If the file is missing, from an older version, or damaged
        """
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["format"] != FORMAT:
                raise ValueError(f"unknown format {state['format']!r}")
            embedder = cls(max_features=int(state["max_features"]))
            vectorizer = TfidfVectorizer(vocabulary=state["vocabulary"], stop_words="english")
            vectorizer.idf_ = np.asarray(state["idf"], dtype=np.float64)
        except FileNotFoundError as e:
            raise IndexNotReadyError(f"{path} doesn't exist yet. Run 'yaaaalrag ingest' to create it.") from e
        except (ValueError, KeyError, TypeError) as e:
            raise IndexNotReadyError(
                f"{path} is damaged or from an older version of yaaaalrag. Run 'yaaaalrag ingest' to recreate it."
            ) from e
        embedder._vectorizer = vectorizer
        return embedder

    def _fitted(self) -> TfidfVectorizer:
        if self._vectorizer is None:
            raise RuntimeError("Embedder not fitted. Call fit() first.")
        return self._vectorizer

    def _state(self) -> dict:
        vectorizer = self._fitted()
        return {
            "format": FORMAT,
            "max_features": self._dimension,
            "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
            "idf": vectorizer.idf_.tolist(),
        }
