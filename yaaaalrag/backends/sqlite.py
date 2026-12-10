"""SQLite + sqlite-vec backend implementation."""

import logging
import sqlite3
from collections.abc import Iterable, Sequence

import numpy as np
import sqlite_vec

from yaaaalrag.backends.base import Chunk, SearchHit, StoredChunk, validate_dimension
from yaaaalrag.config import Config
from yaaaalrag.errors import MissingDependencyError
from yaaaalrag.index_info import SCHEMA_VERSION, IndexInfo, missing_index_error, outdated_index_error
from yaaaalrag.retrieval import query_terms

logger = logging.getLogger(__name__)

# quantization -> (column type, SQL expression wrapping a bound vector)
_VECTOR_COLUMNS = {
    "none": ("float[{dim}] distance_metric=cosine", "?"),
    "int8": ("int8[{dim}] distance_metric=cosine", "vec_int8(?)"),
    "binary": ("bit[{dim}]", "vec_bit(?)"),  # bit columns always use hamming distance
}


class SQLiteBackend:
    """SQLite backend using the sqlite-vec extension.

    `documents`, `vec_documents` and `documents_fts` are linked by rowid. Triggers keep the FTS
    table in sync; vectors are inserted and deleted explicitly.
    """

    def __init__(self, config: Config) -> None:
        """Initialize from the sqlite_path and vector_quantization settings."""
        self.db_path = config.sqlite_path
        self.quantization = config.vector_quantization

    def connect(self) -> sqlite3.Connection:
        """Open the database with sqlite-vec loaded."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except AttributeError as e:
            conn.close()
            raise MissingDependencyError(
                "This Python was built without SQLite extension support, which yaaaalrag needs. "
                "Reinstall it with uv's own Python: uv tool install --managed-python yaaaalrag"
            ) from e
        return conn

    def _encode(self, embedding: Sequence[float]) -> bytes | None:
        """Encode a vector for storage, or return None if it's all zeros."""
        vector = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return None
        if self.quantization == "int8":
            return np.round(vector / norm * 127).astype(np.int8).tobytes()
        if self.quantization == "binary":
            return np.packbits(vector > 0).tobytes()
        return vector.tobytes()

    def setup_database(self, embedding_dim: int) -> None:
        """Create the tables if they don't exist."""
        validate_dimension(embedding_dim)
        column, _ = _VECTOR_COLUMNS[self.quantization]
        # bit columns need a whole number of bytes; np.packbits pads vectors the same way
        column_dim = -(-embedding_dim // 8) * 8 if self.quantization == "binary" else embedding_dim

        conn = self.connect()
        try:
            tables = _table_names(conn)
            if "documents" in tables and "index_info" not in tables:
                raise outdated_index_error()

            with conn:
                # file_path is deliberately not unique: a file has one row per chunk
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        file_path TEXT NOT NULL,
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        metadata TEXT,
                        created_at TEXT DEFAULT (datetime('now'))
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS documents_file_path_idx ON documents (file_path)")
                conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_documents "
                    f"USING vec0(embedding {column.format(dim=column_dim)})"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS index_info (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        schema_version INTEGER NOT NULL,
                        dimension INTEGER NOT NULL,
                        quantization TEXT NOT NULL,
                        embedder TEXT,
                        model TEXT,
                        fingerprint TEXT,
                        updated_at TEXT
                    )
                    """
                )
                conn.execute(
                    "INSERT OR IGNORE INTO index_info (id, schema_version, dimension, quantization) "
                    "VALUES (1, ?, ?, ?)",
                    (SCHEMA_VERSION, embedding_dim, self.quantization),
                )
            self._create_fts(conn)
        finally:
            conn.close()

    @staticmethod
    def _create_fts(conn: sqlite3.Connection) -> None:
        """Create the full-text index and the triggers that keep it in sync."""
        try:
            with conn:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts "
                    "USING fts5(content, content='documents', content_rowid='id')"
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                        INSERT INTO documents_fts(rowid, content) VALUES (new.id, new.content);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, content) VALUES ('delete', old.id, old.content);
                    END
                    """
                )
        except sqlite3.OperationalError as e:
            if "no such module" not in str(e):
                raise
            logger.warning("This SQLite build has no FTS5 support, so keyword search is disabled")

    def get_index_info(self, conn: sqlite3.Connection) -> IndexInfo:
        """Return what the index was built with."""
        tables = _table_names(conn)
        if "documents" not in tables:
            raise missing_index_error()
        if "index_info" not in tables:
            raise outdated_index_error()
        row = conn.execute(
            "SELECT schema_version, dimension, quantization, embedder, model, fingerprint, updated_at "
            "FROM index_info WHERE id = 1"
        ).fetchone()
        if row is None:
            raise outdated_index_error()
        return IndexInfo(*row)

    def get_existing_hashes(self, conn: sqlite3.Connection) -> dict[str, str]:
        """Return a file_path: content_hash mapping of everything indexed."""
        return dict(conn.execute("SELECT DISTINCT file_path, content_hash FROM documents"))

    def get_chunks(self, conn: sqlite3.Connection, file_path: str) -> list[StoredChunk]:
        """Return the stored chunks of one file, in document order."""
        rows = conn.execute(
            "SELECT file_path, content, content_hash, metadata FROM documents WHERE file_path = ? ORDER BY id",
            (file_path,),
        )
        return [StoredChunk(*row) for row in rows]

    def apply_changes(
        self,
        conn: sqlite3.Connection,
        info: IndexInfo,
        *,
        delete_paths: Iterable[str] = (),
        chunks: Iterable[Chunk] = (),
        replace_all: bool = False,
    ) -> int:
        """Delete files, insert chunks and record the index origin in one transaction."""
        _, placeholder = _VECTOR_COLUMNS[self.quantization]
        inserted = 0
        with conn:  # commits on success, rolls back on any exception
            conn.execute("BEGIN IMMEDIATE")
            if replace_all:
                self._delete_all(conn)
            for path in delete_paths:
                # One rowid at a time: with a subquery, vec0 scans the whole table for every file
                rowids = conn.execute("SELECT id FROM documents WHERE file_path = ?", (path,)).fetchall()
                conn.executemany("DELETE FROM vec_documents WHERE rowid = ?", rowids)
                conn.execute("DELETE FROM documents WHERE file_path = ?", (path,))

            for chunk in chunks:
                cursor = conn.execute(
                    "INSERT INTO documents (file_path, content, content_hash, metadata) VALUES (?, ?, ?, ?)",
                    (chunk.file_path, chunk.content, chunk.content_hash, chunk.metadata),
                )
                encoded = self._encode(chunk.embedding)
                if encoded is not None:
                    conn.execute(
                        f"INSERT INTO vec_documents (rowid, embedding) VALUES (?, {placeholder})",
                        (cursor.lastrowid, encoded),
                    )
                inserted += 1

            conn.execute(
                "UPDATE index_info SET embedder = ?, model = ?, fingerprint = ?, updated_at = datetime('now')",
                (info.embedder, info.model, info.fingerprint),
            )
        return inserted

    def search(self, conn: sqlite3.Connection, embedding: Sequence[float], limit: int) -> list[SearchHit]:
        """Return the most similar chunks, scored by cosine similarity (or matching bits for binary)."""
        encoded = self._encode(embedding)
        if encoded is None:
            return []
        _, placeholder = _VECTOR_COLUMNS[self.quantization]
        bits = len(encoded) * 8 if self.quantization == "binary" else None
        rows = conn.execute(
            f"""
            SELECT d.file_path, d.content, v.distance
            FROM vec_documents v JOIN documents d ON d.id = v.rowid
            WHERE v.embedding MATCH {placeholder} AND k = ?
            ORDER BY v.distance
            """,
            (encoded, limit),
        )
        return [SearchHit(path, content, 1 - distance / (bits or 1)) for path, content, distance in rows]

    def search_lexical(self, conn: sqlite3.Connection, query: str, limit: int) -> list[SearchHit]:
        """Return the best keyword matches, ranked by BM25."""
        terms = query_terms(query)
        if not terms or "documents_fts" not in _table_names(conn):
            return []
        rows = conn.execute(
            """
            SELECT d.file_path, d.content, -bm25(documents_fts)
            FROM documents_fts JOIN documents d ON d.id = documents_fts.rowid
            WHERE documents_fts MATCH ?
            ORDER BY bm25(documents_fts)
            LIMIT ?
            """,
            (" OR ".join(f'"{term}"' for term in terms), limit),
        )
        return [SearchHit(*row) for row in rows]

    @staticmethod
    def _delete_all(conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM vec_documents")
        conn.execute("DELETE FROM documents")

    def truncate_documents(self, conn: sqlite3.Connection) -> None:
        """Delete all rows, keeping the schema, and clear the recorded embedder."""
        self.get_index_info(conn)
        with conn:
            self._delete_all(conn)
            conn.execute("UPDATE index_info SET embedder = NULL, model = NULL, fingerprint = NULL, updated_at = NULL")

    def drop_all(self, conn: sqlite3.Connection) -> None:
        """Drop every table, including those from older versions."""
        with conn:
            conn.execute("DROP TRIGGER IF EXISTS documents_ai")
            conn.execute("DROP TRIGGER IF EXISTS documents_ad")
            for table in ("documents_fts", "vec_documents", "embedder_info", "index_info", "documents"):
                conn.execute(f"DROP TABLE IF EXISTS {table}")

    def close(self, conn: sqlite3.Connection) -> None:
        """Close a connection."""
        conn.close()


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
