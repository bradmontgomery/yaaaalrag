"""Tests for SQLite backend."""

from unittest.mock import MagicMock

import pytest

from yaaaalrag.backends.sqlite import SQLiteBackend


@pytest.fixture
def mock_config(tmp_path):
    """Mock configuration object."""
    config = MagicMock()
    config.sqlite_path = tmp_path / "test.db"
    config.vector_quantization = "none"
    return config


@pytest.fixture
def backend(mock_config):
    """Create SQLite backend instance."""
    return SQLiteBackend(mock_config)


def test_init(backend, mock_config):
    """Test backend initialization."""
    assert backend.config == mock_config
    assert backend.db_path == mock_config.sqlite_path
    assert backend.quantization == "none"


def test_connect_creates_database(backend, tmp_path):
    """Test connection creates database file."""
    conn = backend.connect()
    assert backend.db_path.exists()
    conn.close()


def test_get_vector_type_float(backend):
    """Test vector type for float quantization."""
    backend.quantization = "none"
    assert backend._get_vector_type(384) == "float[384]"


def test_get_vector_type_int8(backend):
    """Test vector type for int8 quantization."""
    backend.quantization = "int8"
    # sqlite-vec 0.1.x doesn't support int8[N] vec0 columns; uses float[N] storage
    assert backend._get_vector_type(384) == "float[384]"


def test_get_vector_type_binary(backend):
    """Test vector type for binary quantization."""
    backend.quantization = "binary"
    # sqlite-vec 0.1.x doesn't support bit[N] vec0 columns for insertion; uses float[N]
    assert backend._get_vector_type(384) == "float[384]"


def test_serialize_embedding_float(backend):
    """Test float embedding serialization."""
    backend.quantization = "none"
    embedding = [0.1, 0.2, 0.3]
    result = backend._serialize_embedding(embedding)
    assert isinstance(result, bytes)
    assert len(result) == 12  # 3 floats * 4 bytes


def test_serialize_embedding_int8(backend):
    """Test int8 embedding serialization."""
    backend.quantization = "int8"
    embedding = [0.5, -0.5, 0.0]
    result = backend._serialize_embedding(embedding)
    assert isinstance(result, bytes)
    # Stored as float32 (sqlite-vec 0.1.x int8[N] columns not supported for insertion)
    assert len(result) == 12  # 3 float32 values


def test_serialize_embedding_binary(backend):
    """Test binary embedding serialization."""
    backend.quantization = "binary"
    embedding = [0.5, -0.5, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3]
    result = backend._serialize_embedding(embedding)
    assert isinstance(result, bytes)
    # Stored as float32 (0.0 or 1.0 per dimension) — sqlite-vec 0.1.x doesn't support bit[N]
    assert len(result) == 32  # 8 float32 values


def test_setup_database_creates_tables(backend):
    """Test database setup creates tables."""
    backend.setup_database(128)

    conn = backend.connect()
    cur = conn.cursor()

    # Check documents table exists
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='documents'")
    assert cur.fetchone() is not None

    # Check vec_documents virtual table exists
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vec_documents'")
    assert cur.fetchone() is not None

    cur.close()
    conn.close()


def test_setup_database_invalid_dimension(backend):
    """Test setup fails with invalid dimension."""
    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(-1)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(0)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        backend.setup_database(20000)


def test_insert_and_retrieve_documents(backend):
    """Integration test: insert documents and verify storage."""
    backend.setup_database(3)
    conn = backend.connect()

    batch = [
        ("/path/1.md", "content1", "hash1", [0.1, 0.2, 0.3], '{"size": 100}'),
        ("/path/2.md", "content2", "hash2", [0.4, 0.5, 0.6], '{"size": 200}'),
    ]

    backend.insert_documents(conn, batch)

    # Verify documents were inserted
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents")
    assert cur.fetchone()[0] == 2

    cur.execute("SELECT COUNT(*) FROM vec_documents")
    assert cur.fetchone()[0] == 2

    cur.close()
    conn.close()


def test_delete_documents(backend):
    """Test document deletion."""
    backend.setup_database(3)
    conn = backend.connect()

    # Insert documents
    batch = [
        ("/path/1.md", "content1", "hash1", [0.1, 0.2, 0.3], '{"size": 100}'),
        ("/path/2.md", "content2", "hash2", [0.4, 0.5, 0.6], '{"size": 200}'),
    ]
    backend.insert_documents(conn, batch)

    # Delete one document
    backend.delete_documents(conn, ["/path/1.md"])

    # Verify deletion
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents")
    assert cur.fetchone()[0] == 1

    cur.execute("SELECT file_path FROM documents")
    assert cur.fetchone()[0] == "/path/2.md"

    cur.close()
    conn.close()


def test_delete_documents_empty_list(backend):
    """Test delete with empty list does nothing."""
    backend.setup_database(3)
    conn = backend.connect()
    backend.delete_documents(conn, [])
    conn.close()


def test_get_existing_hashes(backend):
    """Test retrieving existing hashes."""
    backend.setup_database(3)
    conn = backend.connect()

    # Insert documents
    batch = [
        ("/path/1.md", "content1", "hash1", [0.1, 0.2, 0.3], '{"size": 100}'),
        ("/path/2.md", "content2", "hash2", [0.4, 0.5, 0.6], '{"size": 200}'),
    ]
    backend.insert_documents(conn, batch)

    # Get hashes
    hashes = backend.get_existing_hashes(conn)

    assert hashes == {"/path/1.md": "hash1", "/path/2.md": "hash2"}
    conn.close()


def test_search(backend):
    """Integration test: insert and search documents."""
    backend.setup_database(3)
    conn = backend.connect()

    # Insert documents
    batch = [
        ("/path/1.md", "content about cats", "hash1", [0.1, 0.2, 0.3], '{"size": 100}'),
        ("/path/2.md", "content about dogs", "hash2", [0.9, 0.8, 0.7], '{"size": 200}'),
        ("/path/3.md", "content about birds", "hash3", [0.5, 0.5, 0.5], '{"size": 150}'),
    ]
    backend.insert_documents(conn, batch)

    # Search with embedding similar to first document
    query_embedding = [0.1, 0.2, 0.3]
    results = backend.search(conn, query_embedding, limit=2)

    # Should return results (exact similarity will vary)
    assert len(results) == 2
    assert all(len(r) == 3 for r in results)  # (file_path, content, similarity)
    assert all(isinstance(r[2], float) for r in results)  # Similarity is float

    # First result should be the most similar
    assert results[0][0] == "/path/1.md"

    conn.close()


def test_search_with_quantization_int8(backend, tmp_path):
    """Test search with int8 quantization."""
    backend.quantization = "int8"
    backend.setup_database(3)
    conn = backend.connect()

    # Insert documents
    batch = [
        ("/path/1.md", "content1", "hash1", [0.1, 0.2, 0.3], '{"size": 100}'),
        ("/path/2.md", "content2", "hash2", [0.9, 0.8, 0.7], '{"size": 200}'),
    ]
    backend.insert_documents(conn, batch)

    # Search
    query_embedding = [0.1, 0.2, 0.3]
    results = backend.search(conn, query_embedding, limit=2)

    assert len(results) > 0
    conn.close()


def test_close(backend):
    """Test connection closing."""
    conn = backend.connect()
    backend.close(conn)
    # Attempting to use closed connection should fail
    with pytest.raises(Exception):
        conn.cursor()


def test_file_path_is_not_unique(backend):
    """Test that multiple rows can share a file_path (required for chunking)."""
    backend.setup_database(3)
    conn = backend.connect()

    batch = [
        ("/path/1.md", "chunk one", "hash1", [0.1, 0.2, 0.3], '{"chunk_index": 0}'),
        ("/path/1.md", "chunk two", "hash1", [0.4, 0.5, 0.6], '{"chunk_index": 1}'),
    ]
    backend.insert_documents(conn, batch)

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents WHERE file_path = '/path/1.md'")
    assert cur.fetchone()[0] == 2
    cur.close()
    conn.close()


def test_search_lexical(backend):
    """Test lexical (FTS5/BM25) search."""
    backend.setup_database(3)
    conn = backend.connect()

    batch = [
        ("/path/1.md", "the quick brown fox jumps", "hash1", [0.1, 0.2, 0.3], "{}"),
        ("/path/2.md", "a lazy dog sleeps all day", "hash2", [0.4, 0.5, 0.6], "{}"),
    ]
    backend.insert_documents(conn, batch)

    results = backend.search_lexical(conn, "fox", 5)

    assert len(results) == 1
    assert results[0][0] == "/path/1.md"
    conn.close()


def test_search_lexical_deletes_sync_to_fts(backend):
    """Test that deleting documents removes them from the FTS index too."""
    backend.setup_database(3)
    conn = backend.connect()

    batch = [
        ("/path/1.md", "unique keyword zephyr", "hash1", [0.1, 0.2, 0.3], "{}"),
    ]
    backend.insert_documents(conn, batch)
    assert len(backend.search_lexical(conn, "zephyr", 5)) == 1

    backend.delete_documents(conn, ["/path/1.md"])
    assert backend.search_lexical(conn, "zephyr", 5) == []
    conn.close()


def test_truncate_documents(backend):
    """Test truncating clears documents, vectors, and the FTS index."""
    backend.setup_database(3)
    conn = backend.connect()

    batch = [
        ("/path/1.md", "hello world", "hash1", [0.1, 0.2, 0.3], "{}"),
    ]
    backend.insert_documents(conn, batch)

    backend.truncate_documents(conn)

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM vec_documents")
    assert cur.fetchone()[0] == 0
    cur.close()
    assert backend.search_lexical(conn, "hello", 5) == []
    conn.close()


def test_set_embedder_info_degrades_gracefully_on_missing_table(backend):
    """A pre-existing DB without the embedder_info table (predates this feature)
    must not crash ingestion — set_embedder_info should warn and no-op."""
    conn = backend.connect()
    cur = conn.cursor()
    cur.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY)")
    conn.commit()
    cur.close()

    # Should not raise
    backend.set_embedder_info(conn, {"embedder": "tfidf", "model": "tfidf", "dimension": 384})
    assert backend.get_embedder_info(conn) is None

    conn.close()


def test_embedder_info_roundtrip(backend):
    """Test setting and getting embedder identity."""
    backend.setup_database(3)
    conn = backend.connect()

    assert backend.get_embedder_info(conn) is None

    backend.set_embedder_info(conn, {"embedder": "sbert", "model": "all-MiniLM-L6-v2", "dimension": 384})
    info = backend.get_embedder_info(conn)
    assert info == {"embedder": "sbert", "model": "all-MiniLM-L6-v2", "dimension": 384}

    # Setting again updates the single row rather than erroring
    backend.set_embedder_info(conn, {"embedder": "tfidf", "model": "tfidf", "dimension": 384})
    info = backend.get_embedder_info(conn)
    assert info == {"embedder": "tfidf", "model": "tfidf", "dimension": 384}

    conn.close()
