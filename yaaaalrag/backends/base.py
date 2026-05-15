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

    def close(self, conn: Any) -> None:
        """Close connection and cleanup.

        Args:
            conn: Database connection
        """
        ...
