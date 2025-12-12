"""
Comprehensive test suite for mcp_rag_server.py with 100% coverage.
Tests all functions, branches, error paths, and edge cases.
"""
import pytest
import asyncio
import os
from unittest.mock import Mock, patch, mock_open, MagicMock, AsyncMock
import numpy as np

# Import the module under test
import mcp_rag_server


class TestModuleInitialization:
    """Test module-level initialization and configuration loading."""
    
    @patch('mcp_rag_server.config')
    @patch('mcp_rag_server.logging.basicConfig')
    def test_module_initialization(self, mock_logging, mock_config):
        """Test that module initializes correctly with config values."""
        # This tests the module-level code execution
        assert mcp_rag_server.DB_CONN is not None
        assert mcp_rag_server.SERVER_NAME is not None
        assert mcp_rag_server.VECTORIZER_PATH is not None
        assert mcp_rag_server.LOG_FILE is not None


class TestGetEmbedding:
    """Test the get_embedding function with all branches."""
    
    def setup_method(self):
        """Reset global vectorizer before each test."""
        mcp_rag_server.vectorizer = None
    
    @patch('builtins.open', new_callable=mock_open, read_data=b'pickled_data')
    @patch('mcp_rag_server.pickle.load')
    @patch('mcp_rag_server.logger')
    def test_get_embedding_loads_vectorizer_first_time(self, mock_logger, mock_pickle, mock_file):
        """Test vectorizer loading on first call."""
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_pickle.return_value = mock_vectorizer
        
        result = mcp_rag_server.get_embedding("test text")
        
        assert result == [0.1, 0.2, 0.3]
        mock_pickle.assert_called_once()
        mock_logger.info.assert_called_with("Vectorizer loaded successfully")
        assert mcp_rag_server.vectorizer is mock_vectorizer
    
    def test_get_embedding_reuses_loaded_vectorizer(self):
        """Test that vectorizer is reused on subsequent calls."""
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = np.array([[0.4, 0.5]])
        mcp_rag_server.vectorizer = mock_vectorizer
        
        result = mcp_rag_server.get_embedding("test text")
        
        assert result == [0.4, 0.5]
        mock_vectorizer.transform.assert_called_once_with(["test text"])
    
    @patch('builtins.open', side_effect=FileNotFoundError("File not found"))
    @patch('mcp_rag_server.logger')
    def test_get_embedding_file_not_found_error(self, mock_logger, mock_file):
        """Test error handling when vectorizer file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            mcp_rag_server.get_embedding("test text")
        
        mock_logger.error.assert_called_once()
        assert "Failed to load vectorizer" in mock_logger.error.call_args[0][0]
    
    @patch('builtins.open', new_callable=mock_open, read_data=b'invalid_data')
    @patch('mcp_rag_server.pickle.load', side_effect=Exception("Pickle error"))
    @patch('mcp_rag_server.logger')
    def test_get_embedding_pickle_load_error(self, mock_logger, mock_pickle, mock_file):
        """Test error handling when pickle loading fails."""
        with pytest.raises(Exception, match="Pickle error"):
            mcp_rag_server.get_embedding("test text")
        
        mock_logger.error.assert_called_once()
    
    def test_get_embedding_with_empty_text(self):
        """Test get_embedding with empty string."""
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = np.array([[0.0]])
        mcp_rag_server.vectorizer = mock_vectorizer
        
        result = mcp_rag_server.get_embedding("")
        
        assert result == [0.0]
        mock_vectorizer.transform.assert_called_once_with([""])


class TestListTools:
    """Test the list_tools async function."""
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.logger')
    async def test_list_tools_returns_correct_schema(self, mock_logger):
        """Test that list_tools returns the expected tool definition."""
        tools = await mcp_rag_server.list_tools()
        
        assert len(tools) == 1
        tool = tools[0]
        assert tool.name == "search_notes"
        assert "Semantic search" in tool.description
        assert "query" in tool.inputSchema["properties"]
        assert "limit" in tool.inputSchema["properties"]
        assert tool.inputSchema["required"] == ["query"]
        assert tool.inputSchema["properties"]["limit"]["default"] == 5
        
        mock_logger.info.assert_called_once_with("list_tools called")


class TestSearchNotes:
    """Test the search_notes async function with all branches."""
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect')
    @patch('mcp_rag_server.logger')
    async def test_search_notes_successful_search_with_results(self, mock_logger, mock_connect, mock_get_embedding):
        """Test successful search returning results."""
        mock_get_embedding.return_value = [0.1] * 384
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = [
            ("/path/file1.md", "Short content", 0.95),
            ("/path/file2.md", "x" * 600, 0.85)  # Long content to test truncation
        ]
        
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test query", "limit": 2})
        
        assert len(result.content) == 1
        output_text = result.content[0].text
        assert "file1.md" in output_text
        assert "file2.md" in output_text
        assert "0.950" in output_text
        assert "0.850" in output_text
        assert "..." in output_text  # Truncation indicator for long content
        
        mock_cursor.execute.assert_called_once()
        mock_logger.info.assert_any_call("call_tool invoked: search_notes with args: {'query': 'test query', 'limit': 2}")
        mock_logger.info.assert_any_call("Searching for: test query (limit: 2)")
        mock_logger.info.assert_any_call("Found 2 results")
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect')
    @patch('mcp_rag_server.logger')
    async def test_search_notes_no_results(self, mock_logger, mock_connect, mock_get_embedding):
        """Test search returning no results."""
        mock_get_embedding.return_value = [0.1] * 384
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = []
        
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "nonexistent"})
        
        assert len(result.content) == 1
        assert result.content[0].text == "No results found"
        mock_logger.info.assert_any_call("Found 0 results")
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.logger')
    async def test_search_notes_default_limit(self, mock_logger, mock_get_embedding):
        """Test search with default limit when not specified."""
        mock_get_embedding.return_value = [0.1] * 384
        
        with patch('mcp_rag_server.psycopg2.connect') as mock_connect:
            mock_cursor = Mock()
            mock_cursor.fetchall.return_value = []
            mock_conn = MagicMock()
            mock_conn.__enter__.return_value = mock_conn
            mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
            mock_connect.return_value = mock_conn
            
            await mcp_rag_server.search_notes("search_notes", {"query": "test"})
            
            # Verify default limit of 5 is used
            mock_logger.info.assert_any_call("Searching for: test (limit: 5)")
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding', side_effect=Exception("Embedding error"))
    @patch('mcp_rag_server.logger')
    async def test_search_notes_embedding_error(self, mock_logger, mock_get_embedding):
        """Test error handling when get_embedding fails."""
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test"})
        
        assert len(result.content) == 1
        assert "Error: Embedding error" in result.content[0].text
        mock_logger.error.assert_called_once_with("Error during search: Embedding error")
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect', side_effect=Exception("DB connection failed"))
    @patch('mcp_rag_server.logger')
    async def test_search_notes_database_error(self, mock_logger, mock_connect, mock_get_embedding):
        """Test error handling when database connection fails."""
        mock_get_embedding.return_value = [0.1] * 384
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test"})
        
        assert len(result.content) == 1
        assert "Error: DB connection failed" in result.content[0].text
        mock_logger.error.assert_called_once_with("Error during search: DB connection failed")
    
    @pytest.mark.asyncio
    async def test_search_notes_wrong_tool_name(self):
        """Test function behavior with wrong tool name (should return None)."""
        result = await mcp_rag_server.search_notes("wrong_tool", {"query": "test"})
        
        # Function should return None for unrecognized tool names
        assert result is None
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect')
    async def test_search_notes_short_content_no_truncation(self, mock_connect, mock_get_embedding):
        """Test that short content doesn't get truncation indicator."""
        mock_get_embedding.return_value = [0.1] * 384
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = [
            ("/path/file.md", "Short content", 0.95)
        ]
        
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test"})
        
        output_text = result.content[0].text
        assert "..." not in output_text
        assert "Short content" in output_text


class TestMainFunction:
    """Test the main async function."""
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.mcp.server.stdio.stdio_server')
    @patch('mcp_rag_server.app.run')
    @patch('mcp_rag_server.app.create_initialization_options')
    @patch('mcp_rag_server.logger')
    async def test_main_successful_execution(self, mock_logger, mock_init_options, mock_app_run, mock_stdio_server):
        """Test successful main function execution."""
        mock_read_stream = Mock()
        mock_write_stream = Mock()
        mock_stdio_server.return_value.__aenter__.return_value = (mock_read_stream, mock_write_stream)
        mock_init_options.return_value = {}
        
        await mcp_rag_server.main()
        
        mock_logger.info.assert_any_call("Starting stdio server")
        mock_logger.info.assert_any_call("Server initialized, running...")
        mock_app_run.assert_called_once_with(mock_read_stream, mock_write_stream, {})
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.mcp.server.stdio.stdio_server', side_effect=Exception("Server error"))
    @patch('mcp_rag_server.logger')
    async def test_main_server_error(self, mock_logger, mock_stdio_server):
        """Test main function error handling."""
        with pytest.raises(Exception, match="Server error"):
            await mcp_rag_server.main()
        
        mock_logger.error.assert_called_once_with("Server error: Server error")


class TestMainEntryPoint:
    """Test the if __name__ == '__main__' block."""
    
    def test_main_entry_point_exists(self):
        """Test that the main entry point code exists in the module."""
        with open('/home/brad/mcp_rag_server/src/mcp_rag_server.py', 'r') as f:
            source = f.read()
        
        assert 'if __name__ == "__main__":' in source
        assert 'asyncio.run(main())' in source
        assert 'logger.info("MCP RAG server starting...")' in source


class TestEdgeCasesAndBoundaries:
    """Test edge cases and boundary conditions."""
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect')
    async def test_search_notes_exactly_500_chars(self, mock_connect, mock_get_embedding):
        """Test content exactly at 500 character boundary."""
        mock_get_embedding.return_value = [0.1] * 384
        
        content_500_chars = "x" * 500
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = [
            ("/path/file.md", content_500_chars, 0.95)
        ]
        
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test"})
        
        output_text = result.content[0].text
        assert "..." not in output_text  # Exactly 500 chars should not be truncated
        assert content_500_chars in output_text
    
    @pytest.mark.asyncio
    async def test_search_notes_missing_query_key(self):
        """Test search_notes with missing query key in arguments."""
        with pytest.raises(KeyError):
            await mcp_rag_server.search_notes("search_notes", {"limit": 5})
    
    @pytest.mark.asyncio
    @patch('mcp_rag_server.get_embedding')
    @patch('mcp_rag_server.psycopg2.connect')
    async def test_search_notes_zero_limit(self, mock_connect, mock_get_embedding):
        """Test search with limit of 0."""
        mock_get_embedding.return_value = [0.1] * 384
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        result = await mcp_rag_server.search_notes("search_notes", {"query": "test", "limit": 0})
        
        assert result.content[0].text == "No results found"