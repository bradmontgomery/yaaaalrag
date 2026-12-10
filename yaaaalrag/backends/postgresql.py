"""PostgreSQL + pgvector backend implementation."""

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import psycopg2
import psycopg2.extensions
import psycopg2.extras
from psycopg2 import sql

from yaaaalrag.backends.base import Chunk, SearchHit, StoredChunk, validate_dimension
from yaaaalrag.config import Config
from yaaaalrag.index_info import SCHEMA_VERSION, IndexInfo, missing_index_error, outdated_index_error
from yaaaalrag.retrieval import query_terms

logger = logging.getLogger(__name__)

DEFAULT_DATABASE = "notes_rag"
IVFFLAT_MAX_DIMENSIONS = 2000


class PostgreSQLBackend:
    """PostgreSQL backend using the pgvector extension."""

    def __init__(self, config: Config) -> None:
        """Initialize from the connection and vector_index settings."""
        self.vector_index = config.vector_index
        self._params = psycopg2.extensions.parse_dsn(config.db_connection) if config.db_connection else {}
        self._params.setdefault("dbname", DEFAULT_DATABASE)

    def connect(self) -> Any:
        """Open a connection."""
        return psycopg2.connect(**self._params)

    def _create_database_if_missing(self) -> None:
        """Create the target database, if it isn't already reachable."""
        try:
            self.connect().close()
            return
        except psycopg2.OperationalError as e:
            if "does not exist" not in str(e) or "database" not in str(e):
                raise

        conn = psycopg2.connect(**{**self._params, "dbname": "postgres"})
        try:
            conn.autocommit = True  # CREATE DATABASE can't run in a transaction
            with conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(self._params["dbname"])))
            logger.info("Created database '%s'", self._params["dbname"])
        finally:
            conn.close()

    def setup_database(self, embedding_dim: int) -> None:
        """Create the database, extension, tables and indexes if they don't exist."""
        validate_dimension(embedding_dim)
        self._create_database_if_missing()

        conn = self.connect()
        try:
            with conn, conn.cursor() as cur:
                if _table_exists(cur, "documents") and not _table_exists(cur, "index_info"):
                    raise outdated_index_error()

                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                # file_path is deliberately not unique: a file has one row per chunk.
                # embedding is NULL when a chunk has no usable vector.
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        file_path TEXT NOT NULL,
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        embedding vector({embedding_dim}),
                        metadata JSONB,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    )
                    """
                )
                cur.execute("CREATE INDEX IF NOT EXISTS documents_file_path_idx ON documents (file_path)")
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS documents_content_tsv_idx "
                    "ON documents USING gin (to_tsvector('english', content))"
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS index_info (
                        id SMALLINT PRIMARY KEY CHECK (id = 1),
                        schema_version INTEGER NOT NULL,
                        dimension INTEGER NOT NULL,
                        quantization TEXT NOT NULL,
                        embedder TEXT,
                        model TEXT,
                        fingerprint TEXT,
                        updated_at TIMESTAMPTZ
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO index_info (id, schema_version, dimension, quantization) "
                    "VALUES (1, %s, %s, 'none') ON CONFLICT (id) DO NOTHING",
                    (SCHEMA_VERSION, embedding_dim),
                )
                if self.vector_index == "ivfflat":
                    self._create_ivfflat_index(cur, embedding_dim)
        finally:
            conn.close()

    @staticmethod
    def _create_ivfflat_index(cur: Any, embedding_dim: int) -> None:
        """Build an approximate index, sized from the current number of rows."""
        if embedding_dim > IVFFLAT_MAX_DIMENSIONS:
            logger.warning(
                "pgvector can't index vectors over %d dimensions (this index has %d), so searches will scan every row",
                IVFFLAT_MAX_DIMENSIONS,
                embedding_dim,
            )
            return
        cur.execute("SELECT COUNT(*) FROM documents")
        row_count = cur.fetchone()[0]
        if row_count == 0:
            logger.warning("Skipping the ivfflat index: it needs data to train on. Run setup again after ingesting")
            return
        lists = max(row_count // 1000, 1)
        cur.execute("DROP INDEX IF EXISTS documents_embedding_idx")
        cur.execute(
            "CREATE INDEX documents_embedding_idx ON documents "
            f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})"
        )

    def get_index_info(self, conn: Any) -> IndexInfo:
        """Return what the index was built with."""
        with conn, conn.cursor() as cur:
            if not _table_exists(cur, "documents"):
                raise missing_index_error()
            if not _table_exists(cur, "index_info"):
                raise outdated_index_error()
            cur.execute(
                "SELECT schema_version, dimension, quantization, embedder, model, fingerprint, updated_at::text "
                "FROM index_info WHERE id = 1"
            )
            row = cur.fetchone()
        if row is None:
            raise outdated_index_error()
        return IndexInfo(*row)

    def get_existing_hashes(self, conn: Any) -> dict[str, str]:
        """Return a file_path: content_hash mapping of everything indexed."""
        with conn, conn.cursor() as cur:
            cur.execute("SELECT DISTINCT file_path, content_hash FROM documents")
            return dict(cur.fetchall())

    def get_chunks(self, conn: Any, file_path: str) -> list[StoredChunk]:
        """Return the stored chunks of one file, in document order."""
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT file_path, content, content_hash, metadata::text FROM documents "
                "WHERE file_path = %s ORDER BY id",
                (file_path,),
            )
            return [StoredChunk(*row) for row in cur.fetchall()]

    def apply_changes(
        self,
        conn: Any,
        info: IndexInfo,
        *,
        delete_paths: Iterable[str] = (),
        chunks: Iterable[Chunk] = (),
        replace_all: bool = False,
    ) -> int:
        """Delete files, insert chunks and record the index origin in one transaction."""
        inserted = 0

        def rows() -> Iterable[tuple]:
            nonlocal inserted
            for chunk in chunks:
                inserted += 1
                embedding = list(chunk.embedding) if any(chunk.embedding) else None
                yield chunk.file_path, chunk.content, chunk.content_hash, embedding, chunk.metadata

        with conn, conn.cursor() as cur:  # commits on success, rolls back on any exception
            if replace_all:
                cur.execute("DELETE FROM documents")
            paths = list(delete_paths)
            if paths:
                cur.execute("DELETE FROM documents WHERE file_path = ANY(%s)", (paths,))
            psycopg2.extras.execute_values(
                cur,
                "INSERT INTO documents (file_path, content, content_hash, embedding, metadata) VALUES %s",
                rows(),
                template="(%s, %s, %s, %s::vector, %s::jsonb)",
            )
            cur.execute(
                "UPDATE index_info SET embedder = %s, model = %s, fingerprint = %s, updated_at = NOW()",
                (info.embedder, info.model, info.fingerprint),
            )
        return inserted

    def search(self, conn: Any, embedding: Sequence[float], limit: int) -> list[SearchHit]:
        """Return the most similar chunks, scored by cosine similarity."""
        if not any(embedding):
            return []
        vector = list(embedding)
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT file_path, content, 1 - (embedding <=> %s::vector)
                FROM documents
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, vector, limit),
            )
            return [SearchHit(*row) for row in cur.fetchall()]

    def search_lexical(self, conn: Any, query: str, limit: int) -> list[SearchHit]:
        """Return the best keyword matches, ranked by ts_rank."""
        terms = query_terms(query)
        if not terms:
            return []
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT file_path, content, ts_rank(to_tsvector('english', content), q) AS rank
                FROM documents, websearch_to_tsquery('english', %s) AS q
                WHERE to_tsvector('english', content) @@ q
                ORDER BY rank DESC
                LIMIT %s
                """,
                (" or ".join(f'"{term}"' for term in terms), limit),
            )
            return [SearchHit(*row) for row in cur.fetchall()]

    def truncate_documents(self, conn: Any) -> None:
        """Delete all rows, keeping the schema, and clear the recorded embedder."""
        self.get_index_info(conn)
        with conn, conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE documents")
            cur.execute("UPDATE index_info SET embedder = NULL, model = NULL, fingerprint = NULL, updated_at = NULL")

    def drop_all(self, conn: Any) -> None:
        """Drop every table, including those from older versions."""
        with conn, conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS documents, index_info, embedder_info CASCADE")

    def close(self, conn: Any) -> None:
        """Close a connection."""
        conn.close()


def _table_exists(cur: Any, name: str) -> bool:
    cur.execute("SELECT to_regclass(%s) IS NOT NULL", (name,))
    return cur.fetchone()[0]
