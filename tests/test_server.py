"""
Comprehensive test suite for server.py with 100% coverage.
Tests all functions, branches, error paths, and edge cases.
"""

from unittest.mock import Mock, patch

import pytest

# Import the module under test
import yaaaalrag.server as server  # noqa: E402


class TestModuleInitialization:
    """Test module-level initialization and configuration loading."""

    def test_module_initialization(self):
        """Test that module initializes correctly with config values."""
        assert server.BACKEND_TYPE is not None
        assert server.SERVER_NAME is not None
        assert server.EMBEDDER_MODEL is not None
        assert server.EMBEDDER_PATH is not None
        assert server.LOG_FILE is not None


class TestGetEmbedding:
    """Test the get_embedding function with all branches."""

    def setup_method(self):
        """Reset global embedder before each test."""
        server.embedder = None

    @patch("yaaaalrag.server.load_embedder")
    @patch("yaaaalrag.server.logger")
    def test_get_embedding_loads_embedder_first_time(self, mock_logger, mock_load):
        """Test embedder loading on first call."""
        mock_embedder = Mock()
        mock_embedder.embed.return_value = [0.1, 0.2, 0.3]
        mock_load.return_value = mock_embedder

        result = server.get_embedding("test text")

        assert result == [0.1, 0.2, 0.3]
        mock_load.assert_called_once_with(server.EMBEDDER_MODEL, server.EMBEDDER_PATH)
        mock_logger.info.assert_called_with("Embedder (tfidf) loaded successfully")
        assert server.embedder is mock_embedder

    def test_get_embedding_reuses_loaded_embedder(self):
        """Test that embedder is reused on subsequent calls."""
        mock_embedder = Mock()
        mock_embedder.embed.return_value = [0.4, 0.5]
        server.embedder = mock_embedder

        result = server.get_embedding("test text")

        assert result == [0.4, 0.5]
        mock_embedder.embed.assert_called_once_with("test text")

    @patch("yaaaalrag.server.load_embedder", side_effect=FileNotFoundError("File not found"))
    @patch("yaaaalrag.server.logger")
    def test_get_embedding_file_not_found_error(self, mock_logger, mock_load):
        """Test error handling when embedder file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            server.get_embedding("test text")

        mock_logger.error.assert_called_once()
        assert "Failed to load embedder" in mock_logger.error.call_args[0][0]

    @patch("yaaaalrag.server.load_embedder", side_effect=Exception("Load error"))
    @patch("yaaaalrag.server.logger")
    def test_get_embedding_load_error(self, mock_logger, mock_load):
        """Test error handling when embedder loading fails."""
        with pytest.raises(Exception, match="Load error"):
            server.get_embedding("test text")

        mock_logger.error.assert_called_once()

    def test_get_embedding_with_empty_text(self):
        """Test get_embedding with empty string."""
        mock_embedder = Mock()
        mock_embedder.embed.return_value = [0.0]
        server.embedder = mock_embedder

        result = server.get_embedding("")

        assert result == [0.0]
        mock_embedder.embed.assert_called_once_with("")


class TestListTools:
    """Test the list_tools async function."""

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.logger")
    async def test_list_tools_returns_correct_schema(self, mock_logger):
        """Test that list_tools returns the expected tool definition."""
        tools = await server.list_tools()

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

    def _make_backend_mock(self, search_results):
        mock_backend = Mock()
        mock_conn = Mock()
        mock_backend.connect.return_value = mock_conn
        mock_backend.search.return_value = search_results
        mock_backend.search_lexical.return_value = []
        mock_backend.get_embedder_info.return_value = None
        return mock_backend, mock_conn

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.HYBRID_SEARCH", False)
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    @patch("yaaaalrag.server.logger")
    async def test_search_notes_successful_search_with_results(self, mock_logger, mock_get_embedding, mock_get_backend):
        """Test successful search returning results."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, mock_conn = self._make_backend_mock(
            [
                ("/path/file1.md", "Short content", 0.95),
                ("/path/file2.md", "x" * 600, 0.85),  # Long content to test truncation
            ]
        )
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test query", "limit": 2})

        assert len(result.content) == 1
        output_text = result.content[0].text
        assert "file1.md" in output_text
        assert "file2.md" in output_text
        assert "0.950" in output_text
        assert "0.850" in output_text
        assert "..." in output_text  # Truncation indicator for long content

        mock_backend.search.assert_called_once_with(mock_conn, [0.1] * 384, 2)
        mock_logger.info.assert_any_call(
            "call_tool invoked: search_notes with args: {'query': 'test query', 'limit': 2}"
        )
        mock_logger.info.assert_any_call("Searching for: test query (limit: 2)")
        mock_logger.info.assert_any_call("Found 2 results")

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    @patch("yaaaalrag.server.logger")
    async def test_search_notes_no_results(self, mock_logger, mock_get_embedding, mock_get_backend):
        """Test search returning no results."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, _ = self._make_backend_mock([])
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "nonexistent"})

        assert len(result.content) == 1
        assert result.content[0].text == "No results found"
        mock_logger.info.assert_any_call("Found 0 results")

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    @patch("yaaaalrag.server.logger")
    async def test_search_notes_default_limit(self, mock_logger, mock_get_embedding, mock_get_backend):
        """Test search with default limit when not specified."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, _ = self._make_backend_mock([])
        mock_get_backend.return_value = mock_backend

        await server.search_notes("search_notes", {"query": "test"})

        # Verify default limit of 5 is used
        mock_logger.info.assert_any_call("Searching for: test (limit: 5)")

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.get_embedding", side_effect=Exception("Embedding error"))
    @patch("yaaaalrag.server.logger")
    async def test_search_notes_embedding_error(self, mock_logger, mock_get_embedding):
        """Test error handling when get_embedding fails."""
        result = await server.search_notes("search_notes", {"query": "test"})

        assert len(result.content) == 1
        assert "Error: Embedding error" in result.content[0].text
        mock_logger.error.assert_called_once_with("Error during search: Embedding error")

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.get_backend_instance", side_effect=Exception("DB connection failed"))
    @patch("yaaaalrag.server.get_embedding")
    @patch("yaaaalrag.server.logger")
    async def test_search_notes_database_error(self, mock_logger, mock_get_embedding, mock_get_backend):
        """Test error handling when backend instantiation fails."""
        mock_get_embedding.return_value = [0.1] * 384

        result = await server.search_notes("search_notes", {"query": "test"})

        assert len(result.content) == 1
        assert "Error: DB connection failed" in result.content[0].text
        mock_logger.error.assert_called_once_with("Error during search: DB connection failed")

    @pytest.mark.asyncio
    async def test_search_notes_wrong_tool_name(self):
        """Test function behavior with wrong tool name (should return None)."""
        result = await server.search_notes("wrong_tool", {"query": "test"})

        # Function should return None for unrecognized tool names
        assert result is None

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.HYBRID_SEARCH", False)
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    async def test_search_notes_short_content_no_truncation(self, mock_get_embedding, mock_get_backend):
        """Test that short content doesn't get truncation indicator."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, _ = self._make_backend_mock([("/path/file.md", "Short content", 0.95)])
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test"})

        output_text = result.content[0].text
        assert "..." not in output_text
        assert "Short content" in output_text

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.HYBRID_SEARCH", False)
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    async def test_search_notes_embedder_mismatch_raises(self, mock_get_embedding, mock_get_backend):
        """A recorded embedder identity that disagrees with config must abort the search."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, _ = self._make_backend_mock([])
        mock_backend.get_embedder_info.return_value = {
            "embedder": "sbert",
            "model": "all-MiniLM-L6-v2",
            "dimension": 384,
        }
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test"})

        assert "Error:" in result.content[0].text
        assert "Embedder mismatch" in result.content[0].text
        mock_backend.search.assert_not_called()

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.HYBRID_SEARCH", True)
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    async def test_search_notes_hybrid_search_fuses_results(self, mock_get_embedding, mock_get_backend):
        """When hybrid_search is enabled, dense and lexical results are fused via RRF."""
        mock_get_embedding.return_value = [0.1] * 384
        mock_backend, mock_conn = self._make_backend_mock(
            [("/path/dense.md", "dense hit", 0.9), ("/path/both.md", "both hit", 0.8)]
        )
        mock_backend.search_lexical.return_value = [
            ("/path/both.md", "both hit", 5.0),
            ("/path/lexical.md", "lexical hit", 3.0),
        ]
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test", "limit": 5})

        output_text = result.content[0].text
        assert "both.md" in output_text  # appears in both lists, should rank first
        assert "dense.md" in output_text
        assert "lexical.md" in output_text
        mock_backend.search.assert_called_once()
        mock_backend.search_lexical.assert_called_once()
        # Fused result for "both.md" should outrank single-list results
        assert output_text.index("both.md") < output_text.index("dense.md")


class TestMainFunction:
    """Test the main async function."""

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.mcp.server.stdio.stdio_server")
    @patch("yaaaalrag.server.app.run")
    @patch("yaaaalrag.server.app.create_initialization_options")
    @patch("yaaaalrag.server.logger")
    async def test_main_successful_execution(self, mock_logger, mock_init_options, mock_app_run, mock_stdio_server):
        """Test successful main function execution."""
        mock_read_stream = Mock()
        mock_write_stream = Mock()
        mock_stdio_server.return_value.__aenter__.return_value = (
            mock_read_stream,
            mock_write_stream,
        )
        mock_init_options.return_value = {}

        await server.async_main()

        mock_logger.info.assert_any_call("Starting stdio server")
        mock_logger.info.assert_any_call("Server initialized, running...")
        mock_app_run.assert_called_once_with(mock_read_stream, mock_write_stream, {})

    @pytest.mark.asyncio
    @patch(
        "yaaaalrag.server.mcp.server.stdio.stdio_server",
        side_effect=Exception("Server error"),
    )
    @patch("yaaaalrag.server.logger")
    async def test_main_server_error(self, mock_logger, mock_stdio_server):
        """Test main function error handling."""
        with pytest.raises(Exception, match="Server error"):
            await server.async_main()

        mock_logger.error.assert_called_once_with("Server error: Server error")


class TestMainEntryPoint:
    """Test the if __name__ == '__main__' block."""

    def test_main_entry_point_exists(self):
        """Test that the main entry point code exists in the module."""
        import yaaaalrag.server

        server_file = yaaaalrag.server.__file__

        with open(server_file, "r") as f:
            source = f.read()

        assert 'if __name__ == "__main__":' in source
        assert "asyncio.run(async_main())" in source
        assert 'logger.info("MCP RAG server starting...")' in source


class TestEdgeCasesAndBoundaries:
    """Test edge cases and boundary conditions."""

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.HYBRID_SEARCH", False)
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    async def test_search_notes_exactly_500_chars(self, mock_get_embedding, mock_get_backend):
        """Test content exactly at 500 character boundary."""
        mock_get_embedding.return_value = [0.1] * 384

        content_500_chars = "x" * 500
        mock_backend = Mock()
        mock_backend.connect.return_value = Mock()
        mock_backend.search.return_value = [("/path/file.md", content_500_chars, 0.95)]
        mock_backend.get_embedder_info.return_value = None
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test"})

        output_text = result.content[0].text
        assert "..." not in output_text  # Exactly 500 chars should not be truncated
        assert content_500_chars in output_text

    @pytest.mark.asyncio
    async def test_search_notes_missing_query_key(self):
        """Test search_notes with missing query key in arguments."""
        with pytest.raises(KeyError):
            await server.search_notes("search_notes", {"limit": 5})

    @pytest.mark.asyncio
    @patch("yaaaalrag.server.get_backend_instance")
    @patch("yaaaalrag.server.get_embedding")
    async def test_search_notes_zero_limit(self, mock_get_embedding, mock_get_backend):
        """Test search with limit of 0."""
        mock_get_embedding.return_value = [0.1] * 384

        mock_backend = Mock()
        mock_backend.connect.return_value = Mock()
        mock_backend.search.return_value = []
        mock_backend.search_lexical.return_value = []
        mock_backend.get_embedder_info.return_value = None
        mock_get_backend.return_value = mock_backend

        result = await server.search_notes("search_notes", {"query": "test", "limit": 0})

        assert result.content[0].text == "No results found"
