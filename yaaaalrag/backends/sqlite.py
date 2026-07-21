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
        # sqlite-vec 0.1.x doesn't support int8[N] or bit[N] vec0 columns for insertion;
        # all quantization modes use float[N] storage.
        return f"float[{dimension}]"

    def _serialize_embedding(self, embedding: list[float]) -> bytes:
        """Convert float embedding to bytes based on quantization setting.

        Args:
            embedding: Float embedding vector

        Returns:
            Serialized embedding as bytes
        """
        if self.quantization == "int8":
            # Stored as float32 (sqlite-vec 0.1.x doesn't support int8[N] vec0 columns).
            # Quantize to int8 range to reduce effective precision.
            arr = np.array(embedding, dtype=np.float32)
            arr = np.round(arr * 127) / 127
            return struct.pack(f"{len(arr)}f", *arr)
        elif self.quantization == "binary":
            # Threshold at 0: positive -> 1.0, negative/zero -> 0.0, stored as float32
            arr = (np.array(embedding, dtype=np.float32) > 0).astype(np.float32)
            return struct.pack(f"{len(arr)}f", *arr)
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
            # Create main documents table.
            # Note: file_path is intentionally NOT unique — chunked ingestion
            # inserts multiple rows (one per chunk) sharing the same file_path.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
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

            # Lexical (BM25) search via FTS5, synced from `documents` with
            # triggers so insert_documents/delete_documents need no changes.
            # Degrades gracefully if FTS5 isn't compiled into this sqlite3 build.
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                        content, content='documents', content_rowid='id'
                    )
                """
                )
                cur.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                        INSERT INTO documents_fts(rowid, content) VALUES (new.id, new.content);
                    END
                """
                )
                cur.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, content) VALUES ('delete', old.id, old.content);
                    END
                """
                )
                logger.info("Created documents_fts FTS5 table and sync triggers")
            except Exception as e:
                logger.warning(
                    f"FTS5 not available ({e}); lexical/hybrid search will be disabled "
                    "and search_lexical() will return no results."
                )

            # Embedder identity guard: one-row table recording which
            # embedder/model produced the current vectors.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS embedder_info (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    embedder TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    updated_at TEXT DEFAULT (datetime('now'))
                )
            """
            )
            logger.info("Created embedder_info table")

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

                # Insert into vec_documents using rowid to link back to documents
                cur.execute(
                    """
                    INSERT INTO vec_documents (rowid, embedding)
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
                    WHERE rowid IN ({id_placeholders})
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
            # distance is L2; convert to a 0-1 score so higher is better
            cur.execute(
                """
                SELECT d.file_path, d.content, (1.0 / (1.0 + distance)) as score
                FROM vec_documents v
                JOIN documents d ON v.rowid = d.id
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

    def search_lexical(self, conn: Any, query: str, limit: int) -> list[tuple[str, str, float]]:
        """Perform lexical (BM25) search using the FTS5 documents_fts table.

        Args:
            conn: sqlite3 connection
            query: Query text
            limit: Maximum number of results

        Returns:
            List of tuples (file_path, content, rank_score). Returns an empty
            list if FTS5 is unavailable or the query can't be parsed as an
            FTS5 match expression.
        """
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT d.file_path, d.content, -bm25(documents_fts) as score
                FROM documents_fts
                JOIN documents d ON d.id = documents_fts.rowid
                WHERE documents_fts MATCH ?
                ORDER BY bm25(documents_fts)
                LIMIT ?
                """,
                (query, limit),
            )
            results = cur.fetchall()
            return [(row[0], row[1], row[2]) for row in results]
        except Exception as e:
            logger.warning(f"Lexical search unavailable: {e}")
            return []
        finally:
            cur.close()

    def truncate_documents(self, conn: Any) -> None:
        """Delete all rows from documents/vec_documents/embedder_info, keeping schema/indexes.

        Args:
            conn: sqlite3 connection
        """
        cur = conn.cursor()
        try:
            cur.execute("DELETE FROM documents")
            cur.execute("DELETE FROM vec_documents")
            try:
                cur.execute("INSERT INTO documents_fts(documents_fts) VALUES ('delete-all')")
            except Exception:
                pass  # documents_fts unavailable (no FTS5) — nothing to clear
            try:
                cur.execute("DELETE FROM embedder_info")
            except Exception:
                pass  # embedder_info predates this feature on an old DB — nothing to clear
            conn.commit()
        except Exception as e:
            logger.error(f"Error truncating documents: {e}")
            conn.rollback()
            raise
        finally:
            cur.close()

    def drop_all(self, conn: Any) -> None:
        """Drop all tables/triggers this backend created.

        Args:
            conn: sqlite3 connection
        """
        cur = conn.cursor()
        try:
            cur.execute("DROP TRIGGER IF EXISTS documents_ai")
            cur.execute("DROP TRIGGER IF EXISTS documents_ad")
            cur.execute("DROP TABLE IF EXISTS documents_fts")
            cur.execute("DROP TABLE IF EXISTS vec_documents")
            cur.execute("DROP TABLE IF EXISTS embedder_info")
            cur.execute("DROP TABLE IF EXISTS documents")
            conn.commit()
        except Exception as e:
            logger.error(f"Error dropping schema: {e}")
            conn.rollback()
            raise
        finally:
            cur.close()

    def get_embedder_info(self, conn: Any) -> dict | None:
        """Retrieve the recorded embedder identity.

        Args:
            conn: sqlite3 connection

        Returns:
            Dict with 'embedder', 'model', 'dimension', or None if unset
        """
        cur = conn.cursor()
        try:
            cur.execute("SELECT embedder, model, dimension FROM embedder_info WHERE id = 1")
            row = cur.fetchone()
            if row is None:
                return None
            return {"embedder": row[0], "model": row[1], "dimension": row[2]}
        except Exception as e:
            logger.warning(f"Could not fetch embedder info: {e}")
            return None
        finally:
            cur.close()

    def set_embedder_info(self, conn: Any, info: dict) -> None:
        """Record the embedder identity used for the current data.

        Degrades gracefully (logs a warning, does not raise) if the
        embedder_info table doesn't exist yet — e.g. a pre-existing database
        that hasn't been through 'reset-db --recreate' or 'setup-db' since
        this feature was added. The identity guard simply stays dormant
        until the table exists.

        Args:
            conn: sqlite3 connection
            info: Dict with 'embedder', 'model', 'dimension'
        """
        cur = conn.cursor()
        try:
            cur.execute(
                """
                INSERT INTO embedder_info (id, embedder, model, dimension, updated_at)
                VALUES (1, ?, ?, ?, datetime('now'))
                ON CONFLICT(id) DO UPDATE SET
                    embedder = excluded.embedder,
                    model = excluded.model,
                    dimension = excluded.dimension,
                    updated_at = excluded.updated_at
                """,
                (info["embedder"], info["model"], info["dimension"]),
            )
            conn.commit()
        except Exception as e:
            logger.warning(f"Could not record embedder info (run 'setup-db' or 'reset-db --recreate'?): {e}")
            conn.rollback()
        finally:
            cur.close()

    def close(self, conn: Any) -> None:
        """Close SQLite connection.

        Args:
            conn: sqlite3 connection
        """
        conn.close()
