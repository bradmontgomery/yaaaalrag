"""Sentence-transformers (SBERT) embedder implementation."""

import logging
from collections.abc import Sequence
from typing import Any

from yaaaalrag.errors import MissingDependencyError

logger = logging.getLogger(__name__)


class SBERTEmbedder:
    """Semantic embedder that runs a sentence-transformers model locally.

    The model is downloaded from Hugging Face the first time it's used. After that it's read
    from the local cache without contacting the network.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Create an embedder. The model is loaded on first use."""
        self._model_name = model_name
        self._model: Any = None

    @property
    def fingerprint(self) -> str:
        """Identifies the model."""
        return f"sbert:{self._model_name}"

    @property
    def dimension(self) -> int:
        """Length of the vectors."""
        return len(self.embed_many(["dimension probe"])[0])

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts in one batch."""
        if not texts:
            return []
        return self._load_model().encode(list(texts), show_progress_bar=False).tolist()

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise MissingDependencyError(
                    "The sbert embedder needs sentence-transformers. Install the 'sbert' extra: yaaaalrag[sbert]"
                ) from e
            try:
                self._model = SentenceTransformer(self._model_name, local_files_only=True)
            except (OSError, ValueError):
                logger.info("Model %s isn't cached, downloading it", self._model_name)
                self._model = SentenceTransformer(self._model_name)
        return self._model
