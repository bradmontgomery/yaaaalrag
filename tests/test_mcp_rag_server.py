import pytest
from unittest.mock import Mock, patch, mock_open
import numpy as np

from mcp_rag_server import RagServer


class TestRagServer:
    def test_get_embedding_loads_vectorizer(self):
        server = RagServer()
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = np.array([[0.1, 0.2, 0.3]])
        
        with patch('builtins.open', mock_open()), \
             patch('mcp_rag_server.pickle.load', return_value=mock_vectorizer):
            result = server.get_embedding("test")
            
        assert result == [0.1, 0.2, 0.3]
        
    def test_get_embedding_reuses_vectorizer(self):
        server = RagServer()
        mock_vectorizer = Mock()
        mock_vectorizer.transform.return_value.toarray.return_value = np.array([[0.4, 0.5]])
        server.vectorizer = mock_vectorizer
        
        result = server.get_embedding("test")
        
        assert result == [0.4, 0.5]
        
    def test_get_embedding_raises_on_missing_file(self):
        server = RagServer()
        
        with patch('builtins.open', side_effect=FileNotFoundError):
            with pytest.raises(FileNotFoundError):
                server.get_embedding("test")
                
    @pytest.mark.asyncio
    async def test_search_notes_returns_results(self):
        server = RagServer()
        server.get_embedding = Mock(return_value=[0.1] * 384)
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = [
            ("/path/file.md", "content", 0.95)
        ]
        
        with patch('mcp_rag_server.psycopg2.connect') as mock_connect:
            mock_connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = mock_cursor
            
            result = await server.search_notes("search_notes", {"query": "test"})
            
        assert len(result) == 1
        assert "file.md" in result[0].text
        
    @pytest.mark.asyncio
    async def test_search_notes_handles_no_results(self):
        server = RagServer()
        server.get_embedding = Mock(return_value=[0.1] * 384)
        
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = []
        
        with patch('mcp_rag_server.psycopg2.connect') as mock_connect:
            mock_connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = mock_cursor
            
            result = await server.search_notes("search_notes", {"query": "test"})
            
        assert result[0].text == "No results found"
        
    @pytest.mark.asyncio
    async def test_search_notes_handles_errors(self):
        server = RagServer()
        server.get_embedding = Mock(side_effect=Exception("Vectorizer error"))
        
        result = await server.search_notes("search_notes", {"query": "test"})
        
        assert "Error:" in result[0].text