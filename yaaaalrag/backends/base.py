"""Base protocol for vector database backends."""

from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple, Protocol

from yaaaalrag.index_info import IndexInfo


class Chunk(NamedTuple):
    """One stored row: a piece of a document and its vector.

    All chunks of a file share file_path and content_hash.
    """

    file_path: str
    content: str
    content_hash: str
    embedding: Sequence[float]
    metadata: str


class SearchHit(NamedTuple):
    """One search result. Higher scores are better; the scale depends on the search type."""

    file_path: str
    content: str
    score: float


class StoredChunk(NamedTuple):
    """A stored row without its vector."""

    file_path: str
    content: str
    content_hash: str
    metadata: str


class VectorDatabase(Protocol):
    """Operations every vector store must provide.

    Reads and writes raise the driver's own exceptions on failure. Never turn a database error
    into an empty result: callers would take it to mean "nothing is indexed".
    """

    def connect(self) -> Any:
        """Open a connection, to be closed with close()."""
        ...

    def setup_database(self, embedding_dim: int) -> None:
        """Create the database, tables and indexes if they don't exist."""
        ...

    def get_index_info(self, conn: Any) -> IndexInfo:
        """Return what the index was built with.

        Raises:
            IndexNotReadyError: If the tables are missing or from an older version
        """
        ...

    def get_existing_hashes(self, conn: Any) -> dict[str, str]:
        """Return a file_path: content_hash mapping of everything indexed."""
        ...

    def get_chunks(self, conn: Any, file_path: str) -> list[StoredChunk]:
        """Return the stored chunks of one file, in document order."""
        ...

    def apply_changes(
        self,
        conn: Any,
        info: IndexInfo,
        *,
        delete_paths: Iterable[str] = (),
        chunks: Iterable[Chunk] = (),
        replace_all: bool = False,
    ) -> int:
        """Delete files, insert chunks and record the index origin in one transaction.

        Either everything is applied or nothing is. Chunks with an all-zero embedding have no
        direction to compare, so they are stored for lexical search only.

        Args:
            conn: Database connection
            info: Origin to record for the resulting index
            delete_paths: Files whose chunks should be removed first
            chunks: Rows to insert. May be a generator; it's consumed inside the transaction
            replace_all: Remove every existing row first

        Returns:
            Number of chunks inserted
        """
        ...

    def search(self, conn: Any, embedding: Sequence[float], limit: int) -> list[SearchHit]:
        """Return the chunks most similar to a non-zero embedding, best first."""
        ...

    def search_lexical(self, conn: Any, query: str, limit: int) -> list[SearchHit]:
        """Return the chunks that best match the words in a query, best first.

        Any word may match. Returns an empty list if the query has no words or the database
        was built without full-text search.
        """
        ...

    def truncate_documents(self, conn: Any) -> None:
        """Delete all rows, keeping the schema, and clear the recorded embedder."""
        ...

    def drop_all(self, conn: Any) -> None:
        """Drop every table this backend created, including those from older versions."""
        ...

    def close(self, conn: Any) -> None:
        """Close a connection."""
        ...


def validate_dimension(embedding_dim: int) -> None:
    """Check a vector dimension before it's interpolated into DDL.

    Raises:
        ValueError: If it isn't an integer from 1 to 10000
    """
    if not isinstance(embedding_dim, int) or not 0 < embedding_dim <= 10000:
        raise ValueError(f"Invalid embedding dimension: {embedding_dim}")
