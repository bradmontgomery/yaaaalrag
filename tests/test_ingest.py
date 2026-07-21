import json
from unittest.mock import MagicMock, patch

import pytest

# Skip tests that use psycopg2 mocking when psycopg2 is not installed
pytestmark = pytest.mark.skipif(
    not pytest.importorskip("psycopg2", reason="requires psycopg2"), reason="requires psycopg2"
)

from yaaaalrag import ingest_notes  # noqa: E402


@pytest.fixture
def mock_db_connection():
    with patch("psycopg2.connect") as mock_connect:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn
        yield mock_conn


@pytest.fixture
def mock_embedder():
    with patch("yaaaalrag.ingest_notes.get_embedder") as mock_get:
        mock_instance = MagicMock()
        mock_instance.dimension = 384
        mock_instance.embed.return_value = [0.1] * 384
        mock_get.return_value.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def mock_config():
    with patch("yaaaalrag.ingest_notes.config") as mock_cfg:
        mock_cfg.db_connection = "dbname=test"
        mock_cfg.backend_type = "postgresql"
        mock_cfg.ingestion_directories = ["/tmp/notes"]
        mock_cfg.ingestion_extensions = [".md", ".txt"]
        mock_cfg.embedder_model = "tfidf"
        mock_cfg.embedder_path = "/tmp/vectorizer.pkl"
        mock_cfg.ollama_model = ""
        mock_cfg.sbert_model = "all-MiniLM-L6-v2"
        mock_cfg.tfidf_max_features = 384
        mock_cfg.chunk_size = 0
        mock_cfg.chunk_overlap = 0
        yield mock_cfg


def test_compute_file_hash():
    content = "Hello world"
    # echo -n "Hello world" | sha256sum
    expected = "64ec88ca00b268e5ba1a35678a1b5316d212f4f366b2477232534a8aeca37f3c"
    assert ingest_notes.compute_file_hash(content) == expected


def test_document_generator_finds_multiple_extensions(tmp_path):
    """Test that document_generator discovers files of multiple extensions."""
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Markdown", encoding="utf-8")
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Plain text", encoding="utf-8")
    # This should be ignored
    py_file = tmp_path / "script.py"
    py_file.write_text("print('hello')", encoding="utf-8")

    results = list(ingest_notes.document_generator([str(tmp_path)], extensions=[".md", ".txt"]))
    paths = {str(r[0]) for r in results}
    assert str(md_file) in paths
    assert str(txt_file) in paths
    assert str(py_file) not in paths


def test_document_generator_skips_hidden_files(tmp_path):
    """Test that hidden files are skipped."""
    hidden = tmp_path / ".hidden.md"
    hidden.write_text("secret", encoding="utf-8")
    visible = tmp_path / "visible.md"
    visible.write_text("public", encoding="utf-8")

    results = list(ingest_notes.document_generator([str(tmp_path)], extensions=[".md"]))
    paths = {str(r[0]) for r in results}
    assert str(visible) in paths
    assert str(hidden) not in paths


def test_document_generator_skips_extraction_errors(tmp_path):
    """Test that files with extraction errors are skipped with a warning."""
    # Create a file that will cause a UnicodeDecodeError via the TextExtractor
    bad_file = tmp_path / "bad.txt"
    bad_file.write_bytes(b"\x80\x81\x82\x83")
    good_file = tmp_path / "good.txt"
    good_file.write_text("good content", encoding="utf-8")

    results = list(ingest_notes.document_generator([str(tmp_path)], extensions=[".txt"]))
    paths = {str(r[0]) for r in results}
    assert str(good_file) in paths
    assert str(bad_file) not in paths


def test_get_existing_hashes_empty(mock_db_connection):
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = []

    hashes = ingest_notes.get_existing_hashes(mock_db_connection)
    assert hashes == {}


def test_get_existing_hashes_populated(mock_db_connection):
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = [
        ("/path/to/file1.md", "hash1"),
        ("/path/to/file2.md", "hash2"),
    ]

    hashes = ingest_notes.get_existing_hashes(mock_db_connection)
    assert hashes == {"/path/to/file1.md": "hash1", "/path/to/file2.md": "hash2"}


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_incremental_no_changes(mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config):
    # Setup existing hashes
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = [("/tmp/notes/file1.md", "hash1")]
    mock_cur.fetchone.return_value = None  # no recorded embedder identity yet

    # Setup document generator to return same file with same hash
    mock_doc_gen.return_value = [("/tmp/notes/file1.md", "content", "hash1")]

    # Setup content generator for fitting
    mock_content_gen.return_value = iter(["content"])

    ingest_notes.main()

    # Should fit embedder
    mock_embedder.fit.assert_called_once()

    # Should not delete anything
    # Call args list for execute should not contain DELETE or INSERT
    for call in mock_cur.execute.call_args_list:
        query = call[0][0]
        assert "DELETE" not in query
        assert "INSERT" not in query


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_incremental_new_file(mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config):
    # Empty DB
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = []
    mock_cur.fetchone.return_value = None  # no recorded embedder identity yet

    # Mock encoding for execute_values
    mock_cur.connection.encoding = "UTF8"

    # New file
    mock_doc_gen.return_value = [("/tmp/notes/new.md", "new content", "newhash")]
    mock_content_gen.return_value = iter(["new content"])

    # Let's mock it in the module
    with patch("psycopg2.extras.execute_values") as mock_execute_values:
        ingest_notes.main()
        assert mock_execute_values.called
        args = mock_execute_values.call_args
        query = args[0][1]  # second arg is sql
        assert "INSERT INTO documents" in query


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_incremental_modified_file(mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config):
    # DB has old version
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = [("/tmp/notes/file.md", "oldhash")]
    mock_cur.fetchone.return_value = None  # no recorded embedder identity yet

    # Mock encoding for execute_values
    mock_cur.connection.encoding = "UTF8"

    # Disk has new version
    mock_doc_gen.return_value = [("/tmp/notes/file.md", "new content", "newhash")]
    mock_content_gen.return_value = iter(["new content"])

    with patch("psycopg2.extras.execute_values") as mock_execute_values:
        ingest_notes.main()

        # Should delete old
        delete_called = False
        for call in mock_cur.execute.call_args_list:
            if "DELETE FROM documents" in call[0][0]:
                delete_called = True
                break
        assert delete_called

        # Should insert new
        assert mock_execute_values.called
        assert "INSERT INTO documents" in mock_execute_values.call_args[0][1]


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_incremental_deleted_file(mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config):
    # DB has file
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = [("/tmp/notes/deleted.md", "hash")]
    mock_cur.fetchone.return_value = None  # no recorded embedder identity yet

    # Disk is empty
    mock_doc_gen.return_value = []
    mock_content_gen.return_value = iter([])

    ingest_notes.main()

    # Should delete file
    delete_called = False
    for call in mock_cur.execute.call_args_list:
        if "DELETE FROM documents" in call[0][0]:
            delete_called = True
            break
    assert delete_called


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_chunking_enabled_inserts_multiple_rows_per_file(
    mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config
):
    """When chunk_size > 0, a single large file should produce multiple document rows."""
    mock_config.chunk_size = 50
    mock_config.chunk_overlap = 5

    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = []
    mock_cur.fetchone.return_value = None
    mock_cur.connection.encoding = "UTF8"

    long_content = "\n\n".join(f"Paragraph {i} with some filler words here." for i in range(20))
    mock_doc_gen.return_value = [("/tmp/notes/big.md", long_content, "bighash")]
    mock_content_gen.return_value = iter([long_content])

    with patch("psycopg2.extras.execute_values") as mock_execute_values:
        ingest_notes.main()

        assert mock_execute_values.called
        batch = mock_execute_values.call_args[0][2]
        assert len(batch) > 1
        # All chunks share the same file_path and content_hash
        assert all(row[0] == "/tmp/notes/big.md" for row in batch)
        assert all(row[2] == "bighash" for row in batch)
        # Chunk metadata should be present
        for row in batch:
            metadata = json.loads(row[4])
            assert "chunk_index" in metadata
            assert "chunk_count" in metadata


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_chunking_disabled_inserts_one_row_per_file(
    mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config
):
    """When chunk_size == 0 (default), one row per file is inserted with no chunk metadata."""
    mock_config.chunk_size = 0
    mock_config.chunk_overlap = 0

    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = []
    mock_cur.fetchone.return_value = None
    mock_cur.connection.encoding = "UTF8"

    mock_doc_gen.return_value = [("/tmp/notes/small.md", "short content", "hash")]
    mock_content_gen.return_value = iter(["short content"])

    with patch("psycopg2.extras.execute_values") as mock_execute_values:
        ingest_notes.main()

        batch = mock_execute_values.call_args[0][2]
        assert len(batch) == 1
        metadata = json.loads(batch[0][4])
        assert "chunk_index" not in metadata


@patch("yaaaalrag.ingest_notes.document_generator")
@patch("yaaaalrag.ingest_notes.content_generator")
def test_main_embedder_mismatch_aborts_ingestion(
    mock_content_gen, mock_doc_gen, mock_db_connection, mock_embedder, mock_config
):
    """If the DB was ingested with a different embedder/model, main() must abort."""
    mock_cur = mock_db_connection.cursor.return_value.__enter__.return_value
    mock_cur.fetchall.return_value = [("/tmp/notes/file.md", "hash")]
    # Recorded identity differs from mock_config's "tfidf"
    mock_cur.fetchone.return_value = ("sbert", "all-MiniLM-L6-v2", 384)

    mock_doc_gen.return_value = [("/tmp/notes/file.md", "content", "hash")]
    mock_content_gen.return_value = iter(["content"])

    ingest_notes.main()

    # Should not have fit the embedder or executed any DELETE/INSERT
    mock_embedder.fit.assert_not_called()
    for call in mock_cur.execute.call_args_list:
        query = call[0][0]
        assert "DELETE" not in query
        assert "INSERT" not in query
