"""Tests for PostgreSQL backend."""

from unittest.mock import MagicMock, patch

import pytest

from yaaaalrag.backends.postgresql import PostgreSQLBackend


@pytest.fixture
def mock_config():
    """Mock configuration object."""
    config = MagicMock()
    config.db_connection = "dbname=test_db user=test"
    config.vector_index = "none"
    return config


@pytest.fixture
def backend(mock_config):
    """Create PostgreSQL backend instance."""
    return PostgreSQLBackend(mock_config)


def test_init(backend, mock_config):
    """Test backend initialization."""
    assert backend.config == mock_config
    assert backend.connection_string == "dbname=test_db user=test"


@patch("yaaaalrag.backends.postgresql.psycopg2.connect")
def test_connect(mock_connect, backend):
    """Test database connection."""
    mock_conn = MagicMock()
    mock_connect.return_value = mock_conn

    conn = backend.connect()

    mock_connect.assert_called_once_with("dbname=test_db user=test")
    assert conn == mock_conn


@patch("yaaaalrag.backends.postgresql.psycopg2.connect")
def test_setup_database(mock_connect, backend):
    """Test database setup creates tables, lexical index, and embedder_info table."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_connect.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cur

    backend.setup_database(384)

    # Should connect twice (once to postgres, once to notes_rag)
    assert mock_connect.call_count == 2

    # Verify SQL commands were executed
    executed_sql = [call[0][0] for call in mock_cur.execute.call_args_list]

    # Check for key SQL operations
    assert any("CREATE DATABASE notes_rag" in sql or "SELECT 1 FROM pg_database" in sql for sql in executed_sql)
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in executed_sql)
    assert any("CREATE TABLE IF NOT EXISTS documents" in sql for sql in executed_sql)
    assert any("vector(384)" in sql for sql in executed_sql)
    # vector_index=none (default): no ANN index is created, exact scan is used
    assert not any("CREATE INDEX IF NOT EXISTS documents_embedding_idx" in sql for sql in executed_sql)
    # Lexical (GIN) index and embedder identity table are always created
    assert any("documents_content_tsv_idx" in sql for sql in executed_sql)
    assert any("CREATE TABLE IF NOT EXISTS embedder_info" in sql for sql in executed_sql)


@patch("yaaaalrag.backends.postgresql.psycopg2.connect")
def test_setup_database_with_ivfflat_index(mock_connect, backend, mock_config):
    """Test that vector_index='ivfflat' creates an ivfflat index sized from row count."""
    mock_config.vector_index = "ivfflat"
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_connect.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cur
    mock_cur.fetchone.side_effect = [(None,), (4300,)]  # db-exists check, then row count

    backend.setup_database(384)

    executed_sql = [call[0][0] for call in mock_cur.execute.call_args_list]
    assert any("CREATE INDEX IF NOT EXISTS documents_embedding_idx" in sql for sql in executed_sql)
    assert any("lists = 4" in sql for sql in executed_sql)


@patch("yaaaalrag.backends.postgresql.psycopg2.connect")
def test_setup_database_ivfflat_skipped_on_empty_table(mock_connect, backend, mock_config):
    """Test that ivfflat index creation is skipped when the documents table is empty."""
    mock_config.vector_index = "ivfflat"
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_connect.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cur
    mock_cur.fetchone.side_effect = [(None,), (0,)]  # db-exists check, then empty row count

    backend.setup_database(384)

    executed_sql = [call[0][0] for call in mock_cur.execute.call_args_list]
    assert not any("CREATE INDEX IF NOT EXISTS documents_embedding_idx" in sql for sql in executed_sql)


def test_setup_database_invalid_dimension(backend):
    """Test setup fails with invalid dimension."""
    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(-1)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(0)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(20000)


def test_insert_documents(backend):
    """Test batch document insertion."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    batch = [
        ("/path/1.md", "content1", "hash1", [0.1, 0.2], '{"size": 100}'),
        ("/path/2.md", "content2", "hash2", [0.3, 0.4], '{"size": 200}'),
    ]

    with patch("yaaaalrag.backends.postgresql.psycopg2.extras.execute_values") as mock_execute_values:
        backend.insert_documents(mock_conn, batch)

    mock_execute_values.assert_called_once()
    assert mock_execute_values.call_args[0][2] == batch
    mock_conn.commit.assert_called_once()


def test_delete_documents(backend):
    """Test document deletion."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    file_paths = ["/path/1.md", "/path/2.md"]

    backend.delete_documents(mock_conn, file_paths)

    mock_cur.execute.assert_called_once()
    executed_sql = mock_cur.execute.call_args[0][0]
    assert "DELETE FROM documents" in executed_sql
    assert "file_path = ANY" in executed_sql
    mock_conn.commit.assert_called_once()


def test_delete_documents_empty_list(backend):
    """Test delete with empty list does nothing."""
    mock_conn = MagicMock()
    backend.delete_documents(mock_conn, [])
    mock_conn.cursor.assert_not_called()


def test_get_existing_hashes(backend):
    """Test retrieving existing hashes."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchall.return_value = [
        ("/path/1.md", "hash1"),
        ("/path/2.md", "hash2"),
    ]

    hashes = backend.get_existing_hashes(mock_conn)

    assert hashes == {"/path/1.md": "hash1", "/path/2.md": "hash2"}
    mock_cur.execute.assert_called_once()
    executed_sql = mock_cur.execute.call_args[0][0]
    assert "SELECT file_path, content_hash" in executed_sql


def test_get_existing_hashes_error(backend):
    """Test get_existing_hashes handles errors gracefully."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.execute.side_effect = Exception("Database error")

    hashes = backend.get_existing_hashes(mock_conn)

    assert hashes == {}
    mock_conn.rollback.assert_called_once()


def test_search(backend):
    """Test vector similarity search."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchall.return_value = [
        ("/path/1.md", "content1", 0.95),
        ("/path/2.md", "content2", 0.87),
    ]

    embedding = [0.1, 0.2, 0.3]
    results = backend.search(mock_conn, embedding, 2)

    assert results == [("/path/1.md", "content1", 0.95), ("/path/2.md", "content2", 0.87)]
    mock_cur.execute.assert_called_once()
    executed_sql = mock_cur.execute.call_args[0][0]
    assert "embedding <=> %s::vector" in executed_sql
    assert "LIMIT" in executed_sql


def test_close(backend):
    """Test connection closing."""
    mock_conn = MagicMock()
    backend.close(mock_conn)
    mock_conn.close.assert_called_once()


def test_search_lexical(backend):
    """Test lexical (full-text) search."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchall.return_value = [
        ("/path/1.md", "content about cats", 0.5),
        ("/path/2.md", "content about dogs", 0.3),
    ]

    results = backend.search_lexical(mock_conn, "cats", 2)

    assert results == [("/path/1.md", "content about cats", 0.5), ("/path/2.md", "content about dogs", 0.3)]
    executed_sql = mock_cur.execute.call_args[0][0]
    assert "plainto_tsquery" in executed_sql
    assert "ts_rank" in executed_sql


def test_truncate_documents(backend):
    """Test truncating the documents table."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    backend.truncate_documents(mock_conn)

    executed_sql = mock_cur.execute.call_args[0][0]
    assert "TRUNCATE" in executed_sql
    mock_conn.commit.assert_called_once()


def test_get_embedder_info_none(backend):
    """Test get_embedder_info returns None when unset."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchone.return_value = None

    assert backend.get_embedder_info(mock_conn) is None


def test_get_embedder_info_present(backend):
    """Test get_embedder_info returns the recorded identity."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchone.return_value = ("sbert", "all-MiniLM-L6-v2", 384)

    info = backend.get_embedder_info(mock_conn)

    assert info == {"embedder": "sbert", "model": "all-MiniLM-L6-v2", "dimension": 384}


def test_set_embedder_info(backend):
    """Test set_embedder_info upserts the identity row."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    backend.set_embedder_info(mock_conn, {"embedder": "tfidf", "model": "tfidf", "dimension": 384})

    executed_sql = mock_cur.execute.call_args[0][0]
    assert "INSERT INTO embedder_info" in executed_sql
    assert "ON CONFLICT" in executed_sql
    mock_conn.commit.assert_called_once()


def test_set_embedder_info_degrades_gracefully_on_missing_table(backend):
    """A pre-existing DB without the embedder_info table (predates this feature)
    must not crash ingestion — set_embedder_info should warn and no-op."""
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.execute.side_effect = Exception('relation "embedder_info" does not exist')

    # Should not raise
    backend.set_embedder_info(mock_conn, {"embedder": "tfidf", "model": "tfidf", "dimension": 384})

    mock_conn.rollback.assert_called_once()
    mock_conn.commit.assert_not_called()
