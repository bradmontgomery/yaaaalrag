"""Embeddings module for pluggable embedding models."""

from pathlib import Path

from yaaaalrag.embeddings.base import Embedder
from yaaaalrag.embeddings.ollama import OllamaEmbedder
from yaaaalrag.embeddings.sbert import SBERTEmbedder
from yaaaalrag.embeddings.tfidf import TfidfEmbedder

# Registry of available embedders
_EMBEDDER_REGISTRY = {
    "tfidf": TfidfEmbedder,
    "ollama": OllamaEmbedder,
    "sbert": SBERTEmbedder,
}


def get_embedder(model_name: str) -> type[Embedder]:
    """Get embedder class by name.

    Args:
        model_name: Name of the embedder model (e.g., 'tfidf')

    Returns:
        Embedder class

    Raises:
        ValueError: If model_name is not registered
    """
    if model_name not in _EMBEDDER_REGISTRY:
        available = ", ".join(_EMBEDDER_REGISTRY.keys())
        raise ValueError(f"Unknown embedder model: {model_name}. Available: {available}")
    return _EMBEDDER_REGISTRY[model_name]


def load_embedder(model_name: str, path: Path) -> Embedder:
    """Load a fitted embedder from disk.

    Args:
        model_name: Name of the embedder model
        path: Path to the saved embedder

    Returns:
        Loaded Embedder instance

    Raises:
        ValueError: If model_name is not registered
        FileNotFoundError: If embedder file not found
    """
    embedder_class = get_embedder(model_name)
    return embedder_class.load(path)


__all__ = ["Embedder", "OllamaEmbedder", "SBERTEmbedder", "TfidfEmbedder", "get_embedder", "load_embedder"]
