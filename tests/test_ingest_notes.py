import pytest
from unittest.mock import Mock, patch, mock_open
import json

import ingest_notes


class TestIngestNotes:
    @patch('ingest_notes.psycopg2.connect')
    @patch('ingest_notes.Path')
    @patch('ingest_notes.TfidfVectorizer')
    @patch('builtins.open', new_callable=mock_open, read_data="test content")
    @patch('ingest_notes.pickle.dump')
    def test_main_processes_documents(self, mock_pickle, mock_file, mock_vectorizer_cls, mock_path_cls, mock_connect):
        # Setup mocks
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1] * 384]
        mock_vectorizer_cls.return_value = mock_vectorizer
        
        mock_file_obj = Mock()
        mock_file_obj.__str__ = Mock(return_value="/test/file.md")
        mock_path_cls.return_value.rglob.return_value = [mock_file_obj]
        
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        # Run
        ingest_notes.main()
        
        # Verify
        mock_vectorizer.fit.assert_called_once()
        mock_pickle.assert_called_once()
        mock_cursor.execute.assert_called()
        
    @patch('ingest_notes.Path')
    @patch('builtins.open', side_effect=Exception("File error"))
    def test_handles_file_read_errors(self, mock_file, mock_path_cls):
        mock_file_obj = Mock()
        mock_file_obj.__str__ = Mock(return_value="/bad/file.md")
        mock_path_cls.return_value.rglob.return_value = [mock_file_obj]
        
        # Should not raise exception
        with patch('ingest_notes.psycopg2.connect'), \
             patch('ingest_notes.TfidfVectorizer'), \
             patch('ingest_notes.pickle.dump'):
            ingest_notes.main()