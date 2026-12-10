"""Database backend factory."""

from yaaaalrag.backends.base import Chunk, SearchHit, StoredChunk, VectorDatabase
from yaaaalrag.config import Config
from yaaaalrag.errors import MissingDependencyError


def get_backend(config: Config) -> VectorDatabase:
    """Create the configured database backend.

    Raises:
        MissingDependencyError: If the backend's driver isn't installed
    """
    # Imported on demand so a missing driver only matters to those who need it
    if config.backend_type == "sqlite":
        from yaaaalrag.backends.sqlite import SQLiteBackend

        return SQLiteBackend(config)
    try:
        from yaaaalrag.backends.postgresql import PostgreSQLBackend
    except ImportError as e:
        raise MissingDependencyError(
            "The PostgreSQL backend needs psycopg2. Install the 'postgresql' extra: yaaaalrag[postgresql]"
        ) from e
    return PostgreSQLBackend(config)


__all__ = ["Chunk", "SearchHit", "StoredChunk", "VectorDatabase", "get_backend"]
