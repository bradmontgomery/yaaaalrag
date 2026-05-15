"""Ollama embedder implementation for local embedding models."""

import json
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


class OllamaEmbedder:
    """Text embedder using Ollama API for local embedding models.

    Supports any embedding model available in Ollama (e.g., embeddinggemma:latest, nomic-embed-text:latest).
    """

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434") -> None:
        """Initialize Ollama embedder.

        Args:
            model: Name of the Ollama embedding model (e.g., 'embeddinggemma:latest')
            base_url: Base URL of the Ollama server (default: http://127.0.0.1:11434)
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension: int | None = None
        self._fitted = False

    @property
    def dimension(self) -> int:
        """Dimension of the embedding vectors.

        Raises:
            RuntimeError: If embedder not fitted or dimension couldn't be determined
        """
        if self._dimension is None:
            raise RuntimeError("Dimension not determined. Call fit() first to determine embedding dimension.")
        return self._dimension

    def fit(self, documents) -> None:
        """Fit the embedder by determining the embedding dimension.

        For Ollama embedders, 'fitting' means calling embed() on a sample document
        to determine the vector dimension. Unlike TF-IDF, the dimension is determined
        by the Ollama model itself.

        Args:
            documents: Iterable of text documents (only first one is used to determine dimension)

        Raises:
            ValueError: If documents iterable is empty
            Exception: If Ollama API call fails
        """
        # Obtain the first document from the iterable to determine dimension
        doc_iter = iter(documents)
        try:
            first_document = next(doc_iter)
        except StopIteration:
            raise ValueError("At least one document is required to fit the embedder")

        sample_embedding = self._call_ollama_embed(first_document)
        self._dimension = len(sample_embedding)
        self._fitted = True
        logger.info(f"Ollama embedder fitted. Embedding dimension: {self._dimension}")

    def embed(self, text: str) -> list[float]:
        """Embed text using Ollama API.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding

        Raises:
            RuntimeError: If embedder not fitted
            Exception: If Ollama API call fails
        """
        if not self._fitted:
            raise RuntimeError("Embedder not fitted. Call fit() first.")
        return self._call_ollama_embed(text)

    def _call_ollama_embed(self, text: str) -> list[float]:
        """Make an API call to Ollama to embed text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding

        Raises:
            requests.RequestException: If HTTP request fails
            json.JSONDecodeError: If response is not valid JSON
            KeyError: If response doesn't contain expected 'embedding' field
        """
        # Import config to get timeout setting (avoid circular import at top level)
        from yaaaalrag.config import config

        raw_timeout = config.get("embedding", "ollama_timeout", "30")
        try:
            timeout = int(raw_timeout)
        except (TypeError, ValueError):
            logger.warning(
                "Invalid 'ollama_timeout' value %r in configuration; falling back to default 30 seconds",
                raw_timeout,
            )
            timeout = 30

        url = f"{self._base_url}/api/embed"
        payload = {"model": self._model, "input": text}

        try:
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            if "embeddings" in data:
                embeddings = data["embeddings"]
                if not embeddings:
                    raise ValueError("Ollama returned empty embeddings list — input may be blank or too short")
                return embeddings[0]
            return data["embedding"]
        except requests.exceptions.HTTPError as e:
            raise requests.RequestException(
                f"HTTP error from Ollama server: {e.response.status_code} {e.response.reason}"
            ) from e
        except requests.exceptions.ConnectionError as e:
            raise requests.RequestException(
                f"Failed to connect to Ollama server at {self._base_url}. "
                f"Ensure Ollama is running and the base_url is correct."
            ) from e
        except requests.exceptions.Timeout as e:
            raise requests.RequestException(
                f"Ollama request timed out. The model {self._model} may not be available."
            ) from e
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError("Invalid JSON response from Ollama", "", 0) from e
        except KeyError as e:
            raise KeyError("Unexpected Ollama response format - missing 'embedding' or 'embeddings' field") from e

    def save(self, path: Path) -> None:
        """Save the embedder configuration to disk.

        For Ollama embedders, we only save the model name and base_url since the
        model is managed by the Ollama server.

        Args:
            path: Path where to save the embedder configuration

        Raises:
            RuntimeError: If embedder not fitted
        """
        if not self._fitted:
            raise RuntimeError("Embedder not fitted. Call fit() first.")

        path.parent.mkdir(parents=True, exist_ok=True)
        config = {"model": self._model, "base_url": self._base_url, "dimension": self._dimension}
        with open(path, "w") as f:
            json.dump(config, f)
        logger.info(f"Ollama embedder configuration saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "OllamaEmbedder":
        """Load an embedder configuration from disk.

        Args:
            path: Path to the saved embedder configuration

        Returns:
            Loaded OllamaEmbedder instance

        Raises:
            FileNotFoundError: If embedder file not found
            json.JSONDecodeError: If file is not valid JSON
            KeyError: If required fields are missing
        """
        if not path.exists():
            raise FileNotFoundError(f"Embedder file not found: {path}")

        with open(path) as f:
            config = json.load(f)

        embedder = cls(model=config["model"], base_url=config["base_url"])
        embedder._dimension = config["dimension"]
        embedder._fitted = True
        logger.info(f"Ollama embedder loaded from {path}")
        return embedder
