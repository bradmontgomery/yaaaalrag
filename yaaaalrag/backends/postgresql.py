"""PostgreSQL + pgvector backend implementation."""

import logging
from typing import Any

import psycopg2
import psycopg2.extras
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

logger = logging.getLogger(__name__)


class PostgreSQLBackend:
    """PostgreSQL backend using pgvector extension."""

    def __init__(self, config):
        """Initialize PostgreSQL backend.

        Args:
            config: Configuration object with db_connection property
        """
        self.config = config
        self.connection_string = config.db_connection

    def connect(self) -> Any:
        """Establish PostgreSQL connection.

        Returns:
            psycopg2 connection object
        """
        return psycopg2.connect(self.connection_string)

    def setup_database(self, embedding_dim: int) -> None:
        """Create PostgreSQL database, tables, and indexes.

        Args:
            embedding_dim: Dimension of embedding vectors
        """
        # Validate embedding dimension
        if not isinstance(embedding_dim, int) or embedding_dim <= 0 or embedding_dim > 10000:
            raise ValueError(f"Invalid embedding dimension: {embedding_dim}")

        # Parse connection string to determine target DB and connection params
        dsn_params = psycopg2.extensions.parse_dsn(self.connection_string) if self.connection_string else {}
        target_db = dsn_params.get("dbname", "notes_rag")
        maintenance_params = {k: v for k, v in dsn_params.items() if k != "dbname"}
        maintenance_params["dbname"] = "postgres"

        # Connect to maintenance database to create target database if needed
        try:
            conn = psycopg2.connect(**maintenance_params)
            conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
            cur = conn.cursor()

            # Check if database exists
            cur.execute("SELECT 1 FROM pg_database WHERE datname=%s", (target_db,))
            exists = cur.fetchone()

            if not exists:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
                logger.info(f"Created database '{target_db}'")
            else:
                logger.info(f"Database '{target_db}' already exists")

            cur.close()
            conn.close()
        except Exception as e:
            logger.error(f"Error creating database: {e}")
            raise

        # Connect to target database to create extension and table
        try:
            conn = psycopg2.connect(**{**dsn_params, "dbname": target_db})
            cur = conn.cursor()

            # Create vector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            logger.info("Created vector extension")

            # Create documents table with dynamic vector dimension
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT,
                    embedding vector({embedding_dim}),
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """
            )
            logger.info("Created documents table")

            # Ensure content_hash column exists (for existing tables)
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT")

            # ivfflat and hnsw indexes are limited to 2000 dimensions
            if embedding_dim <= 2000:
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS documents_embedding_idx
                    ON documents USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """
                )
                logger.info("Created vector index")
            else:
                logger.warning(
                    f"Embedding dimension {embedding_dim} exceeds pgvector's 2000-dimension index limit. "
                    "Skipping index creation — similarity search will use an exact sequential scan."
                )

            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            raise

    def insert_documents(self, conn: Any, batch: list[tuple]) -> None:
        """Batch insert documents with embeddings.

        Args:
            conn: psycopg2 connection
            batch: List of tuples (file_path, content, content_hash, embedding, metadata)
        """
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                "INSERT INTO documents (file_path, content, content_hash, embedding, metadata) VALUES %s",
                batch,
            )
        conn.commit()

    def delete_documents(self, conn: Any, file_paths: list[str]) -> None:
        """Delete documents by file path.

        Args:
            conn: psycopg2 connection
            file_paths: List of file paths to delete
        """
        if not file_paths:
            return

        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE file_path = ANY(%s)", (file_paths,))
        conn.commit()

    def get_existing_hashes(self, conn: Any) -> dict[str, str]:
        """Retrieve file_path: content_hash mapping.

        Args:
            conn: psycopg2 connection

        Returns:
            Dictionary mapping file paths to content hashes
        """
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT file_path, content_hash FROM documents WHERE content_hash IS NOT NULL")
                results = cur.fetchall()
                return {row[0]: row[1] for row in results}
        except Exception as e:
            logger.warning(f"Could not fetch existing hashes: {e}")
            conn.rollback()
            return {}

    def search(self, conn: Any, embedding: list[float], limit: int) -> list[tuple[str, str, float]]:
        """Perform vector similarity search using cosine distance.

        Args:
            conn: psycopg2 connection
            embedding: Query embedding vector
            limit: Maximum number of results

        Returns:
            List of tuples (file_path, content, similarity_score)
        """
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT file_path, content, 1 - (embedding <=> %s::vector) as similarity
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding, embedding, limit),
            )
            results = cur.fetchall()
            return [(row[0], row[1], row[2]) for row in results]

    def close(self, conn: Any) -> None:
        """Close PostgreSQL connection.

        Args:
            conn: psycopg2 connection
        """
        conn.close()
