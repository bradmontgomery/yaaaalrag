"""Pluggable embedding models."""

from yaaaalrag.config import Config
from yaaaalrag.embeddings.base import Embedder
from yaaaalrag.embeddings.ollama import OllamaEmbedder
from yaaaalrag.embeddings.sbert import SBERTEmbedder
from yaaaalrag.embeddings.tfidf import TfidfEmbedder
from yaaaalrag.errors import ConfigError


def create_embedder(config: Config) -> Embedder:
    """Create the configured embedder. TF-IDF is returned unfitted.

    Raises:
        ConfigError: If the embedder's settings are incomplete
    """
    if config.embedder_model == "tfidf":
        return TfidfEmbedder(max_features=config.tfidf_max_features)
    if config.embedder_model == "sbert":
        return SBERTEmbedder(model_name=config.sbert_model)
    if not config.ollama_model:
        raise ConfigError("ollama_model must be set in config.ini to use the 'ollama' embedder")
    return OllamaEmbedder(config.ollama_model, config.ollama_base_url, config.ollama_timeout)


def load_embedder(config: Config) -> Embedder:
    """Return the configured embedder ready for use, loading fitted TF-IDF state from disk.

    Raises:
        IndexNotReadyError: If TF-IDF hasn't been fitted yet
    """
    if config.embedder_model == "tfidf":
        return TfidfEmbedder.load(config.embedder_path)
    return create_embedder(config)


__all__ = [
    "Embedder",
    "OllamaEmbedder",
    "SBERTEmbedder",
    "TfidfEmbedder",
    "create_embedder",
    "load_embedder",
]
