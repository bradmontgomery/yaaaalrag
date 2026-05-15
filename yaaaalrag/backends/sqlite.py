"""SQLite + sqlite-vec backend implementation."""

import logging
import struct
from typing import Any

import numpy as np
import sqlite_vec

logger = logging.getLogger(__name__)


class SQLiteBackend:
    """SQLite backend using sqlite-vec extension."""

    def __init__(self, config):
        """Initialize SQLite backend.

        Args:
            config: Configuration object with sqlite_path and vector_quantization properties
        """
        self.config = config
        self.db_path = config.sqlite_path
        self.quantization = config.vector_quantization

    def connect(self) -> Any:
        """Establish SQLite connection with sqlite-vec loaded.

        Returns:
            sqlite3 connection object with sqlite-vec extension loaded
        """
        import sqlite3

        # Ensure parent directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(self.db_path))

        # Load sqlite-vec extension
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)

        return conn

    def _get_vector_type(self, dimension: int) -> str:
        """Get the vec0 column type string based on quantization.

        Args:
            dimension: Vector dimension

        Returns:
            Type string for vec0 virtual table
        """
        # All quantization modes use float[N] storage
        # binary uses bit-packed format, others use float32
        if self.quantization == "binary":
            return f"bit[{dimension}]"
        else:
            # float (default) and int8 both use float[N] in sqlite-vec
            return f"float[{dimension}]"

    def _serialize_embedding(self, embedding: list[float]) -> bytes:
        """Convert float embedding to bytes based on quantization setting.

        Args:
            embedding: Float embedding vector

        Returns:
            Serialized embedding as bytes
        """
        if self.quantization == "int8":
            # For int8 quantization in sqlite-vec, we still use float32 format
            # but with reduced precision. sqlite-vec will handle the quantization.
            # Scale values to reduce precision then convert to float32
            arr = np.array(embedding, dtype=np.float32)
            # Quantize to int8 range and back to float32
            arr = np.round(arr * 127) / 127
            return struct.pack(f"{len(arr)}f", *arr)
        elif self.quantization == "binary":
            # Threshold at 0: positive -> 1, negative/zero -> 0
            arr = np.array(embedding, dtype=np.float32) > 0
            return np.packbits(arr).tobytes()
        else:
            # Float32 (default)
            return struct.pack(f"{len(embedding)}f", *embedding)

    def setup_database(self, embedding_dim: int) -> None:
        """Create SQLite tables and virtual tables.

        Args:
            embedding_dim: Dimension of embedding vectors
        """
        # Validate embedding dimension
        if not isinstance(embedding_dim, int) or embedding_dim <= 0 or embedding_dim > 10000:
            raise ValueError(f"Invalid embedding dimension: {embedding_dim}")

        conn = self.connect()
        cur = conn.cursor()

        try:
            # Create main documents table
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT,
                    metadata TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                )
            """
            )
            logger.info("Created documents table")

            # Create vec0 virtual table for embeddings
            # sqlite-vec vec0 tables use the virtual table rowid as the primary key,
            # so only valid vec0 column definitions should be declared here.
            vector_type = self._get_vector_type(embedding_dim)
            cur.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_documents USING vec0(
                    embedding {vector_type}
                )
            """
            )
            logger.info(f"Created vec_documents virtual table with {vector_type}")

            conn.commit()
            logger.info("Database setup complete")
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()

    def insert_documents(self, conn: Any, batch: list[tuple]) -> None:
        """Batch insert documents with embeddings.

        Args:
            conn: sqlite3 connection
            batch: List of tuples (file_path, content, content_hash, embedding, metadata)
        """
        cur = conn.cursor()

        try:
            for file_path, content, content_hash, embedding, metadata in batch:
                # Insert into documents table
                cur.execute(
                    """
                    INSERT INTO documents (file_path, content, content_hash, metadata)
                    VALUES (?, ?, ?, ?)
                    """,
                    (file_path, content, content_hash, metadata),
                )
                doc_id = cur.lastrowid

                # Serialize embedding
                embedding_bytes = self._serialize_embedding(embedding)

                # Insert into vec_documents
                cur.execute(
                    """
                    INSERT INTO vec_documents (document_id, embedding)
                    VALUES (?, ?)
                    """,
                    (doc_id, embedding_bytes),
                )

            conn.commit()
        except Exception as e:
            logger.error(f"Error inserting documents: {e}")
            conn.rollback()
            raise
        finally:
            cur.close()

    def delete_documents(self, conn: Any, file_paths: list[str]) -> None:
        """Delete documents by file path.

        Args:
            conn: sqlite3 connection
            file_paths: List of file paths to delete
        """
        if not file_paths:
            return

        cur = conn.cursor()

        try:
            # Get document IDs to delete from vec_documents
            placeholders = ",".join("?" * len(file_paths))
            cur.execute(
                f"""
                SELECT id FROM documents
                WHERE file_path IN ({placeholders})
                """,
                file_paths,
            )
            doc_ids = [row[0] for row in cur.fetchall()]

            # Delete from vec_documents first (foreign key concept)
            if doc_ids:
                id_placeholders = ",".join("?" * len(doc_ids))
                cur.execute(
                    f"""
                    DELETE FROM vec_documents
                    WHERE document_id IN ({id_placeholders})
                    """,
                    doc_ids,
                )

            # Delete from documents table
            cur.execute(
                f"""
                DELETE FROM documents
                WHERE file_path IN ({placeholders})
                """,
                file_paths,
            )

            conn.commit()
        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
            conn.rollback()
            raise
        finally:
            cur.close()

    def get_existing_hashes(self, conn: Any) -> dict[str, str]:
        """Retrieve file_path: content_hash mapping.

        Args:
            conn: sqlite3 connection

        Returns:
            Dictionary mapping file paths to content hashes
        """
        cur = conn.cursor()
        try:
            cur.execute("SELECT file_path, content_hash FROM documents WHERE content_hash IS NOT NULL")
            results = cur.fetchall()
            return {row[0]: row[1] for row in results}
        except Exception as e:
            logger.warning(f"Could not fetch existing hashes: {e}")
            return {}
        finally:
            cur.close()

    def search(self, conn: Any, embedding: list[float], limit: int) -> list[tuple[str, str, float]]:
        """Perform vector similarity search using cosine distance.

        Args:
            conn: sqlite3 connection
            embedding: Query embedding vector
            limit: Maximum number of results

        Returns:
            List of tuples (file_path, content, similarity_score)
        """
        cur = conn.cursor()

        try:
            # Serialize query embedding
            embedding_bytes = self._serialize_embedding(embedding)

            # Perform vector search using vec_documents
            # sqlite-vec KNN query requires a 'k = ?' parameter in the WHERE clause
            cur.execute(
                """
                SELECT d.file_path, d.content, (1 - distance) as similarity
                FROM vec_documents v
                JOIN documents d ON v.document_id = d.id
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (embedding_bytes, limit),
            )

            results = cur.fetchall()
            return [(row[0], row[1], row[2]) for row in results]
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise
        finally:
            cur.close()

    def close(self, conn: Any) -> None:
        """Close SQLite connection.

        Args:
            conn: sqlite3 connection
        """
        conn.close()
