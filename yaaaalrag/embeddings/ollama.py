"""Ollama embedder implementation for local embedding models."""

from collections.abc import Sequence

import requests

from yaaaalrag.errors import YaaaalragError

DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class OllamaError(YaaaalragError):
    """The Ollama server couldn't be reached or returned an unusable response."""


class OllamaEmbedder:
    """Semantic embedder that uses an embedding model served by Ollama."""

    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 30) -> None:
        """Create an embedder.

        Args:
            model: Ollama embedding model, such as 'nomic-embed-text'
            base_url: Address of the Ollama server
            timeout: Seconds to wait for a response
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def fingerprint(self) -> str:
        """Identifies the model."""
        return f"ollama:{self._model}"

    @property
    def dimension(self) -> int:
        """Length of the vectors."""
        return len(self.embed_many(["dimension probe"])[0])

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts in one request.

        Raises:
            OllamaError: If the server can't be reached or its response is unusable
        """
        if not texts:
            return []
        try:
            response = requests.post(
                f"{self._base_url}/api/embed",
                json={"model": self._model, "input": list(texts)},
                timeout=self._timeout,
            )
            response.raise_for_status()
            embeddings = response.json()["embeddings"]
        except requests.ConnectionError as e:
            raise OllamaError(f"Can't connect to Ollama at {self._base_url}. Is it running?") from e
        except requests.Timeout as e:
            raise OllamaError(
                f"Ollama didn't respond within {self._timeout} seconds. "
                "Raise ollama_timeout if the model is slow to load."
            ) from e
        except requests.HTTPError as e:
            hint = f" Try 'ollama pull {self._model}'." if e.response.status_code == 404 else ""
            raise OllamaError(f"Ollama returned HTTP {e.response.status_code} {e.response.reason}.{hint}") from e
        except (requests.RequestException, KeyError, TypeError, ValueError) as e:
            raise OllamaError(f"Ollama returned an unexpected response: {e!r}") from e
        if len(embeddings) != len(texts) or not all(embeddings):
            raise OllamaError(f"Ollama returned {len(embeddings)} usable embeddings for {len(texts)} texts.")
        return embeddings
