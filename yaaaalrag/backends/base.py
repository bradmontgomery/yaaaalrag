"""Base protocol for vector database backends."""

from typing import Any, Protocol


class VectorDatabase(Protocol):
    """Protocol for vector database backends.

    All backend implementations must follow this interface to provide
    consistent database operations across different vector stores.
    """

    def connect(self) -> Any:
        """Establish database connection.

        Returns:
            Connection object (type varies by backend)
        """
        ...

    def setup_database(self, embedding_dim: int) -> None:
        """Create tables, indexes, and extensions.

        Args:
            embedding_dim: Dimension of embedding vectors
        """
        ...

    def insert_documents(self, conn: Any, batch: list[tuple]) -> None:
        """Batch insert documents with embeddings.

        Args:
            conn: Database connection
            batch: List of tuples containing (file_path, content, content_hash, embedding, metadata)
        """
        ...

    def delete_documents(self, conn: Any, file_paths: list[str]) -> None:
        """Delete documents by file path.

        Args:
            conn: Database connection
            file_paths: List of file paths to delete
        """
        ...

    def get_existing_hashes(self, conn: Any) -> dict[str, str]:
        """Retrieve file_path: content_hash mapping.

        Args:
            conn: Database connection

        Returns:
            Dictionary mapping file paths to content hashes
        """
        ...

    def search(self, conn: Any, embedding: list[float], limit: int) -> list[tuple[str, str, float]]:
        """Perform vector similarity search.

        Args:
            conn: Database connection
            embedding: Query embedding vector
            limit: Maximum number of results

        Returns:
            List of tuples containing (file_path, content, similarity_score)
        """
        ...

    def search_lexical(self, conn: Any, query: str, limit: int) -> list[tuple[str, str, float]]:
        """Perform lexical (BM25/full-text) search.

        Args:
            conn: Database connection
            query: Query text
            limit: Maximum number of results

        Returns:
            List of tuples containing (file_path, content, rank_score).
            Returns an empty list if lexical search is unavailable (e.g.
            FTS5 not compiled into the local sqlite3 build).
        """
        ...

    def truncate_documents(self, conn: Any) -> None:
        """Delete all rows from the documents table (and any lexical index),
        keeping the schema and indexes in place. Also clears the recorded
        embedder identity, since the data it described no longer exists.

        Args:
            conn: Database connection
        """
        ...

    def drop_all(self, conn: Any) -> None:
        """Drop all tables/indexes/triggers this backend created.

        Used before setup_database() to force a true schema rebuild (e.g. to
        pick up a schema change like removing SQLite's file_path UNIQUE
        constraint), since CREATE TABLE IF NOT EXISTS alone won't alter an
        existing table's definition.

        Args:
            conn: Database connection
        """
        ...

    def get_embedder_info(self, conn: Any) -> dict | None:
        """Retrieve the embedder identity recorded at the last successful ingestion.

        Args:
            conn: Database connection

        Returns:
            Dict with keys 'embedder', 'model', 'dimension', or None if no
            ingestion has recorded one yet.
        """
        ...

    def set_embedder_info(self, conn: Any, info: dict) -> None:
        """Record the embedder identity used for the current data.

        Args:
            conn: Database connection
            info: Dict with keys 'embedder', 'model', 'dimension'
        """
        ...

    def close(self, conn: Any) -> None:
        """Close connection and cleanup.

        Args:
            conn: Database connection
        """
        ...
