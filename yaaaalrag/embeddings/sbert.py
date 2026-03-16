"""Sentence-transformers (SBERT) embedder implementation."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SBERTEmbedder:
    """Text embedder using sentence-transformers for local semantic embeddings.

    Uses pretrained models from HuggingFace (cached locally after first download).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Initialize SBERT embedder.

        Args:
            model_name: HuggingFace model name (default: all-MiniLM-L6-v2)
        """
        self._model_name = model_name
        self._model = None
        self._dimension: int | None = None
        self._fitted = False

    @property
    def dimension(self) -> int:
        """Dimension of the embedding vectors."""
        if self._dimension is None:
            raise RuntimeError("Dimension not determined. Call fit() first to determine embedding dimension.")
        return self._dimension

    def _load_model(self):
        """Load the sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def fit(self, documents) -> None:
        """Fit the embedder by loading the model and determining dimension.

        Args:
            documents: Iterable of text documents (only first one is used)

        Raises:
            ValueError: If documents iterable is empty
        """
        doc_iter = iter(documents)
        try:
            first_document = next(doc_iter)
        except StopIteration:
            raise ValueError("At least one document is required to fit the embedder")

        model = self._load_model()
        sample_embedding = model.encode(first_document)
        self._dimension = len(sample_embedding)
        self._fitted = True
        logger.info(f"SBERT embedder fitted. Model: {self._model_name}, dimension: {self._dimension}")

    def embed(self, text: str) -> list[float]:
        """Embed text using sentence-transformers.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        if not self._fitted:
            raise RuntimeError("Embedder not fitted. Call fit() first.")
        model = self._load_model()
        return model.encode(text).tolist()

    def save(self, path: Path) -> None:
        """Save embedder configuration to disk.

        The actual model is cached by HuggingFace Hub, so we only save metadata.

        Args:
            path: Path where to save the embedder configuration
        """
        if not self._fitted:
            raise RuntimeError("Embedder not fitted. Call fit() first.")

        path.parent.mkdir(parents=True, exist_ok=True)
        config = {"model_name": self._model_name, "dimension": self._dimension}
        with open(path, "w") as f:
            json.dump(config, f)
        logger.info(f"SBERT embedder configuration saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "SBERTEmbedder":
        """Load an embedder configuration from disk.

        Args:
            path: Path to the saved embedder configuration

        Returns:
            Loaded SBERTEmbedder instance
        """
        if not path.exists():
            raise FileNotFoundError(f"Embedder file not found: {path}")

        with open(path) as f:
            config = json.load(f)

        embedder = cls(model_name=config["model_name"])
        embedder._dimension = config["dimension"]
        embedder._fitted = True
        embedder._load_model()
        logger.info(f"SBERT embedder loaded from {path}")
        return embedder
