"""Database backend registry and factory."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from yaaaalrag.backends.base import VectorDatabase
    from yaaaalrag.config import Config


def get_backend(backend_type: str, config: "Config") -> "VectorDatabase":
    """Get database backend instance.

    Args:
        backend_type: Type of backend ('sqlite' or 'postgresql')
        config: Configuration object

    Returns:
        VectorDatabase backend instance

    Raises:
        ValueError: If backend_type is not registered
    """
    # Import backends here to avoid circular imports
    from yaaaalrag.backends.postgresql import PostgreSQLBackend
    from yaaaalrag.backends.sqlite import SQLiteBackend

    _BACKEND_REGISTRY = {
        "sqlite": SQLiteBackend,
        "postgresql": PostgreSQLBackend,
    }

    if backend_type not in _BACKEND_REGISTRY:
        available = ", ".join(_BACKEND_REGISTRY.keys())
        raise ValueError(f"Unknown backend: {backend_type}. Available: {available}")

    backend_class = _BACKEND_REGISTRY[backend_type]
    return backend_class(config)


__all__ = ["VectorDatabase", "get_backend"]
