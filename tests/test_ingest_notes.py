import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock, mock_open, call
from pathlib import Path

import ingest_notes


class TestIngestion:
    @patch("ingest_notes.psycopg2.connect")
    @patch("ingest_notes.Path")
    @patch("ingest_notes.TfidfVectorizer")
    @patch("builtins.open", new_callable=mock_open, read_data="# Test Note\nContent here")
    @patch("pickle.dump")
    def test_main_ingests_documents(self, mock_pickle_dump, mock_file, mock_vectorizer_class, mock_path, mock_connect):
        # Setup mocks
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_class.return_value = mock_vectorizer
        
        mock_md_file = Mock(spec=Path)
        mock_md_file.__str__.return_value = "/test/file.md"
        mock_path.return_value.rglob.return_value = [mock_md_file]
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        # Run
        ingest_notes.main()
        
        # Verify vectorizer was fitted
        mock_vectorizer.fit.assert_called_once()
        
        # Verify vectorizer was saved
        mock_pickle_dump.assert_called_once()
        
        # Verify TRUNCATE was called
        truncate_calls = [call for call in mock_cursor.execute.call_args_list if "TRUNCATE" in str(call)]
        assert len(truncate_calls) == 1
        
        # Verify INSERT was called
        insert_calls = [call for call in mock_cursor.execute.call_args_list if "INSERT" in str(call)]
        assert len(insert_calls) >= 1

    @patch("ingest_notes.psycopg2.connect")
    @patch("ingest_notes.Path")
    @patch("ingest_notes.TfidfVectorizer")
    @patch("builtins.open", new_callable=mock_open)
    @patch("pickle.dump")
    def test_truncates_content_to_8000_chars(self, mock_pickle_dump, mock_file, mock_vectorizer_class, mock_path, mock_connect):
        long_content = "x" * 10000
        mock_file.return_value.read.return_value = long_content
        
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_class.return_value = mock_vectorizer
        
        mock_md_file = Mock(spec=Path)
        mock_md_file.__str__.return_value = "/test/file.md"
        mock_path.return_value.rglob.return_value = [mock_md_file]
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        ingest_notes.main()
        
        # Verify fit was called with truncated content
        fit_call_args = mock_vectorizer.fit.call_args[0][0]
        assert all(len(doc) <= 8000 for doc in fit_call_args)

    @patch("ingest_notes.psycopg2.connect")
    @patch("ingest_notes.Path")
    @patch("ingest_notes.TfidfVectorizer")
    @patch("builtins.open", side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "invalid"))
    @patch("pickle.dump")
    def test_handles_file_read_errors(self, mock_pickle_dump, mock_file, mock_vectorizer_class, mock_path, mock_connect):
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_class.return_value = mock_vectorizer
        
        mock_md_file = Mock(spec=Path)
        mock_md_file.__str__.return_value = "/test/bad_file.md"
        mock_path.return_value.rglob.return_value = [mock_md_file]
        
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn
        
        # Should not raise, just skip the bad file
        ingest_notes.main()
        
        # Verify vectorizer was still fitted (with empty list)
        mock_vectorizer.fit.assert_called_once()

    @patch("ingest_notes.psycopg2.connect")
    @patch("ingest_notes.Path")
    @patch("ingest_notes.TfidfVectorizer")
    @patch("builtins.open", new_callable=mock_open, read_data="content")
    @patch("pickle.dump")
    def test_processes_multiple_directories(self, mock_pickle_dump, mock_file, mock_vectorizer_class, mock_path, mock_connect):
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_class.return_value = mock_vectorizer
        
        # Mock multiple files from multiple directories
        mock_files = [Mock(spec=Path) for _ in range(3)]
        for i, f in enumerate(mock_files):
            f.__str__.return_value = f"/test/dir{i}/file.md"
        
        mock_path.return_value.rglob.return_value = mock_files
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        ingest_notes.main()
        
        # Verify all files were processed
        insert_calls = [call for call in mock_cursor.execute.call_args_list if "INSERT" in str(call)]
        assert len(insert_calls) >= len(ingest_notes.DIRS) * len(mock_files)

    @patch("ingest_notes.psycopg2.connect")
    @patch("ingest_notes.Path")
    @patch("ingest_notes.TfidfVectorizer")
    @patch("builtins.open", new_callable=mock_open, read_data="content")
    @patch("pickle.dump")
    def test_includes_metadata_in_insert(self, mock_pickle_dump, mock_file, mock_vectorizer_class, mock_path, mock_connect):
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_class.return_value = mock_vectorizer
        
        mock_md_file = Mock(spec=Path)
        mock_md_file.__str__.return_value = "/test/file.md"
        mock_path.return_value.rglob.return_value = [mock_md_file]
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        ingest_notes.main()
        
        # Verify INSERT includes metadata
        insert_calls = [call for call in mock_cursor.execute.call_args_list if "INSERT" in str(call)]
        assert len(insert_calls) >= 1
        # Check that metadata column is included
        assert "metadata" in str(insert_calls[0])
