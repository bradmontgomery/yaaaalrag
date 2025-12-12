import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock, mock_open
import pickle

from mcp_rag_server import get_embedding, app


class TestGetEmbedding:
    @patch("mcp_rag_server.vectorizer", None)
    @patch("builtins.open", new_callable=mock_open, read_data=b"pickled_data")
    @patch("pickle.load")
    def test_lazy_loads_vectorizer(self, mock_pickle_load, mock_file):
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.1, 0.2, 0.3]]
        mock_pickle_load.return_value = mock_vectorizer
        
        result = get_embedding("test query")
        
        assert result == [0.1, 0.2, 0.3]
        mock_pickle_load.assert_called_once()
        mock_vectorizer.transform.assert_called_once_with(["test query"])

    @patch("mcp_rag_server.vectorizer")
    def test_reuses_loaded_vectorizer(self, mock_vectorizer):
        mock_vectorizer.transform.return_value.toarray.return_value = [[0.4, 0.5]]
        
        result = get_embedding("another query")
        
        assert result == [0.4, 0.5]
        mock_vectorizer.transform.assert_called_once_with(["another query"])

    @patch("mcp_rag_server.vectorizer", None)
    @patch("builtins.open", side_effect=FileNotFoundError)
    def test_raises_on_missing_vectorizer(self, mock_file):
        with pytest.raises(FileNotFoundError):
            get_embedding("test")


class TestSearchNotesTool:
    @pytest.mark.asyncio
    async def test_list_tools_returns_search_notes(self):
        tools = await app._tool_manager.list_tools()
        
        assert len(tools) == 1
        assert tools[0].name == "search_notes"
        assert "query" in tools[0].inputSchema["properties"]
        assert "limit" in tools[0].inputSchema["properties"]

    @pytest.mark.asyncio
    @patch("mcp_rag_server.psycopg2.connect")
    @patch("mcp_rag_server.get_embedding")
    async def test_search_returns_results(self, mock_embedding, mock_connect):
        mock_embedding.return_value = [0.1] * 384
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            ("/path/file.md", "content here", 0.95),
            ("/path/other.md", "more content", 0.85)
        ]
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        handler = app._tool_manager._tools["search_notes"]
        result = await handler(name="search_notes", arguments={"query": "test", "limit": 5})
        
        assert len(result) == 1
        assert "file.md" in result[0].text
        assert "0.950" in result[0].text

    @pytest.mark.asyncio
    @patch("mcp_rag_server.psycopg2.connect")
    @patch("mcp_rag_server.get_embedding")
    async def test_search_handles_no_results(self, mock_embedding, mock_connect):
        mock_embedding.return_value = [0.1] * 384
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        handler = app._tool_manager._tools["search_notes"]
        result = await handler(name="search_notes", arguments={"query": "nonexistent"})
        
        assert result[0].text == "No results found"

    @pytest.mark.asyncio
    @patch("mcp_rag_server.psycopg2.connect")
    @patch("mcp_rag_server.get_embedding")
    async def test_search_handles_db_error(self, mock_embedding, mock_connect):
        mock_embedding.return_value = [0.1] * 384
        mock_connect.side_effect = Exception("DB connection failed")
        
        handler = app._tool_manager._tools["search_notes"]
        result = await handler(name="search_notes", arguments={"query": "test"})
        
        assert "Error:" in result[0].text
        assert "DB connection failed" in result[0].text

    @pytest.mark.asyncio
    @patch("mcp_rag_server.psycopg2.connect")
    @patch("mcp_rag_server.get_embedding")
    async def test_search_truncates_long_content(self, mock_embedding, mock_connect):
        mock_embedding.return_value = [0.1] * 384
        long_content = "x" * 1000
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [("/path/file.md", long_content, 0.95)]
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        handler = app._tool_manager._tools["search_notes"]
        result = await handler(name="search_notes", arguments={"query": "test"})
        
        assert "..." in result[0].text
        assert "x" * 500 in result[0].text

    @pytest.mark.asyncio
    @patch("mcp_rag_server.psycopg2.connect")
    @patch("mcp_rag_server.get_embedding")
    async def test_search_no_ellipsis_for_short_content(self, mock_embedding, mock_connect):
        mock_embedding.return_value = [0.1] * 384
        short_content = "short"
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [("/path/file.md", short_content, 0.95)]
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        handler = app._tool_manager._tools["search_notes"]
        result = await handler(name="search_notes", arguments={"query": "test"})
        
        assert "..." not in result[0].text
        assert "short" in result[0].text
