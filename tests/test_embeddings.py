"""
Comprehensive test suite for embeddings abstraction.
Tests the embedder protocol, factory, and TF-IDF and Ollama implementations.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from yaaaalrag.embeddings import get_embedder, load_embedder
from yaaaalrag.embeddings.base import Embedder
from yaaaalrag.embeddings.ollama import OllamaEmbedder
from yaaaalrag.embeddings.tfidf import TfidfEmbedder


class TestEmbedderProtocol:
    """Test the Embedder protocol interface."""

    def test_embedder_protocol_has_required_attributes(self):
        """Test that Embedder protocol defines required attributes."""
        # Verify the protocol is defined
        assert hasattr(Embedder, "__annotations__")


class TestTfidfEmbedder:
    """Test the TF-IDF embedder implementation."""

    def test_tfidf_embedder_initialization(self):
        """Test TfidfEmbedder initialization."""
        embedder = TfidfEmbedder()
        assert embedder.dimension == 384
        assert embedder._vectorizer is None

    def test_tfidf_fit_creates_vectorizer(self):
        """Test that fit creates and fits a vectorizer."""
        embedder = TfidfEmbedder()
        documents = ["hello world", "machine learning", "artificial intelligence"]

        embedder.fit(documents)

        assert embedder._vectorizer is not None
        assert embedder._vectorizer.max_features == 384
        assert embedder._vectorizer.stop_words == "english"

    def test_tfidf_embed_returns_correct_dimension(self):
        """Test that embed returns vectors with correct dimension."""
        embedder = TfidfEmbedder()
        # Create diverse enough corpus to potentially get 384 features
        documents = [f"document {i} with various content and words for indexing" for i in range(100)]
        embedder.fit(documents)

        embedding = embedder.embed("hello world")

        assert isinstance(embedding, list)
        # Actual dimension depends on vocabulary size, but should be <= 384
        assert len(embedding) <= 384
        assert len(embedding) > 0
        assert all(isinstance(val, float) for val in embedding)

    def test_tfidf_embed_not_fitted_raises_error(self):
        """Test that embed raises error if not fitted."""
        embedder = TfidfEmbedder()

        with pytest.raises(RuntimeError, match="not fitted"):
            embedder.embed("test text")

    def test_tfidf_embed_with_empty_text(self):
        """Test embed with empty string."""
        embedder = TfidfEmbedder()
        # Create diverse enough corpus to get 384 features
        documents = [f"document {i} with various content and words for indexing" for i in range(100)]
        embedder.fit(documents)

        embedding = embedder.embed("")

        assert isinstance(embedding, list)
        # Actual dimension depends on vocabulary size, but should be <= 384
        assert len(embedding) <= 384
        assert len(embedding) > 0

    def test_tfidf_save_creates_file(self):
        """Test that save creates a file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            embedder = TfidfEmbedder()
            documents = ["hello world"] * 10
            embedder.fit(documents)

            save_path = Path(tmpdir) / "embedder.pkl"
            embedder.save(save_path)

            assert save_path.exists()
            assert save_path.stat().st_size > 0

    def test_tfidf_save_not_fitted_raises_error(self):
        """Test that save raises error if not fitted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            embedder = TfidfEmbedder()
            save_path = Path(tmpdir) / "embedder.pkl"

            with pytest.raises(RuntimeError, match="not fitted"):
                embedder.save(save_path)

    def test_tfidf_save_creates_parent_directories(self):
        """Test that save creates parent directories if they don't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            embedder = TfidfEmbedder()
            documents = ["hello world"] * 10
            embedder.fit(documents)

            save_path = Path(tmpdir) / "deep" / "nested" / "path" / "embedder.pkl"
            embedder.save(save_path)

            assert save_path.exists()

    def test_tfidf_load_from_saved_file(self):
        """Test loading an embedder from a saved file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save embedder with diverse corpus
            embedder = TfidfEmbedder()
            documents = [f"document {i} with various content and words for indexing" for i in range(100)]
            embedder.fit(documents)

            save_path = Path(tmpdir) / "embedder.pkl"
            embedder.save(save_path)

            # Load embedder
            loaded = TfidfEmbedder.load(save_path)

            assert isinstance(loaded, TfidfEmbedder)
            assert loaded.dimension == 384
            assert loaded._vectorizer is not None

            # Verify loaded embedder works
            embedding = loaded.embed("hello world")
            assert len(embedding) <= 384
            assert len(embedding) > 0

    def test_tfidf_load_nonexistent_file_raises_error(self):
        """Test that load raises error for nonexistent file."""
        with pytest.raises(FileNotFoundError):
            TfidfEmbedder.load(Path("/nonexistent/path/embedder.pkl"))

    def test_tfidf_consistency_between_fit_and_embed(self):
        """Test that fit and embed are consistent."""
        embedder = TfidfEmbedder()
        documents = ["hello", "world", "test"]
        embedder.fit(documents)

        # Embedding same text should produce same vector
        embed1 = embedder.embed("hello")
        embed2 = embedder.embed("hello")

        assert embed1 == embed2

    def test_tfidf_different_texts_produce_different_embeddings(self):
        """Test that different texts produce different embeddings."""
        embedder = TfidfEmbedder()
        documents = ["hello world"] * 20
        embedder.fit(documents)

        embed1 = embedder.embed("hello")
        embed2 = embedder.embed("goodbye")

        # Should be different (with very high probability)
        assert embed1 != embed2


class TestTfidfMaxFeatures:
    """Test configurable TF-IDF vocabulary size."""

    def test_default_max_features_is_384(self):
        embedder = TfidfEmbedder()
        assert embedder.dimension == 384

    def test_custom_max_features(self):
        embedder = TfidfEmbedder(max_features=2048)
        assert embedder.dimension == 2048
        documents = [f"document {i} with various content and words for indexing" for i in range(100)]
        embedder.fit(documents)
        assert embedder._vectorizer.max_features == 2048

        embedding = embedder.embed("hello world")
        assert len(embedding) == 2048

    def test_custom_max_features_persists_through_save_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            embedder = TfidfEmbedder(max_features=512)
            embedder.fit(["hello world"] * 10)

            save_path = Path(tmpdir) / "embedder.pkl"
            embedder.save(save_path)

            loaded = TfidfEmbedder.load(save_path)
            assert loaded.dimension == 512


class TestGetEmbedderFactory:
    """Test the get_embedder factory function."""

    def test_get_embedder_tfidf(self):
        """Test getting TF-IDF embedder."""
        embedder_class = get_embedder("tfidf")
        assert embedder_class is TfidfEmbedder

    def test_get_embedder_invalid_model(self):
        """Test that invalid model name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown embedder model"):
            get_embedder("nonexistent_model")

    def test_get_embedder_error_message_includes_available_models(self):
        """Test that error message lists available models."""
        with pytest.raises(ValueError, match="tfidf"):
            get_embedder("invalid")


class TestLoadEmbedderFactory:
    """Test the load_embedder factory function."""

    def test_load_embedder_tfidf(self):
        """Test loading TF-IDF embedder."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save embedder with diverse corpus
            embedder = TfidfEmbedder()
            documents = [f"document {i} with various content and words for indexing" for i in range(100)]
            embedder.fit(documents)

            save_path = Path(tmpdir) / "embedder.pkl"
            embedder.save(save_path)

            # Load using factory
            loaded = load_embedder("tfidf", save_path)

            assert isinstance(loaded, TfidfEmbedder)
            embedding = loaded.embed("hello")
            assert len(embedding) <= 384
            assert len(embedding) > 0

    def test_load_embedder_invalid_model(self):
        """Test that load_embedder with invalid model raises ValueError."""
        with pytest.raises(ValueError, match="Unknown embedder model"):
            load_embedder("invalid", Path("/tmp/dummy.pkl"))

    def test_load_embedder_file_not_found(self):
        """Test that load_embedder with nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_embedder("tfidf", Path("/nonexistent/embedder.pkl"))


class TestEmbedderIntegration:
    """Integration tests for the embedder system."""

    def test_full_workflow_fit_save_load(self):
        """Test complete workflow: create, fit, save, load, embed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Step 1: Create and fit embedder
            embedder = TfidfEmbedder()
            documents = [
                "machine learning is awesome",
                "neural networks are powerful",
                "embeddings help with semantics",
            ]
            embedder.fit(documents)

            original_embedding = embedder.embed("machine learning")

            # Step 2: Save embedder
            save_path = Path(tmpdir) / "embedder.pkl"
            embedder.save(save_path)

            # Step 3: Load embedder using factory
            loaded_embedder = load_embedder("tfidf", save_path)

            # Step 4: Verify loaded embedder produces same embeddings
            loaded_embedding = loaded_embedder.embed("machine learning")

            assert original_embedding == loaded_embedding

    def test_multiple_embedders_independent(self):
        """Test that multiple embedder instances are independent."""
        embedder1 = TfidfEmbedder()
        embedder2 = TfidfEmbedder()

        # Create diverse enough corpora
        # "common" word appears in all docs of set 1 (low IDF)
        docs1 = [f"common document {i}" for i in range(50)]
        # "common" word appears in only one doc of set 2 (high IDF)
        docs2 = [f"foo bar baz {i}" for i in range(49)] + ["common"]

        embedder1.fit(docs1)
        embedder2.fit(docs2)

        # Embeddings of "common" should be different due to different IDF values
        embed1 = embedder1.embed("common")
        embed2 = embedder2.embed("common")

        # Verify vectors are not all zeros (word was found)
        assert any(val != 0 for val in embed1), "embed1 is all zeros"
        assert any(val != 0 for val in embed2), "embed2 is all zeros"

        assert embed1 != embed2

    def test_embedder_with_large_document_corpus(self):
        """Test embedder with large number of documents."""
        embedder = TfidfEmbedder()
        # Create 1000 documents
        documents = [f"document {i} with some content" for i in range(1000)]

        embedder.fit(documents)

        embedding = embedder.embed("document 500")
        assert len(embedding) == 384
        assert all(isinstance(val, float) for val in embedding)

    def test_embedder_with_unicode_text(self):
        """Test embedder with unicode text."""
        embedder = TfidfEmbedder()
        # Create diverse enough corpus with unicode
        documents = (
            [f"hello world {i}" for i in range(50)]
            + [f"世界 document {i}" for i in range(50)]
            + ["مرحبا"] * 50
            + ["🚀 rocket"] * 50
        )
        embedder.fit(documents)

        embedding = embedder.embed("世界")
        assert len(embedding) <= 384
        assert len(embedding) > 0


class TestOllamaEmbedder:
    """Test the Ollama embedder implementation."""

    def test_ollama_embedder_initialization(self):
        """Test OllamaEmbedder initialization."""
        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        assert embedder._model == "embeddinggemma:latest"
        assert embedder._base_url == "http://127.0.0.1:11434"
        assert embedder._dimension is None
        assert not embedder._fitted

    def test_ollama_embedder_custom_base_url(self):
        """Test OllamaEmbedder with custom base URL."""
        embedder = OllamaEmbedder(model="nomic-embed-text:latest", base_url="http://localhost:11434")
        assert embedder._base_url == "http://localhost:11434"

    def test_ollama_embedder_base_url_trailing_slash_removed(self):
        """Test that trailing slashes are removed from base URL."""
        embedder = OllamaEmbedder(model="test:latest", base_url="http://localhost:11434/")
        assert embedder._base_url == "http://localhost:11434"

    def test_ollama_dimension_not_fitted_raises_error(self):
        """Test that accessing dimension raises error if not fitted."""
        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        with pytest.raises(RuntimeError, match="not determined"):
            _ = embedder.dimension

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_fit_determines_dimension(self, mock_post):
        """Test that fit determines embedding dimension."""
        # Mock response with 768-dimensional embedding
        mock_response = MagicMock()
        mock_response.json.return_value = {"embedding": [0.1] * 768}
        mock_post.return_value = mock_response

        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        embedder.fit(["hello world"])

        assert embedder.dimension == 768
        assert embedder._fitted

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_embed_calls_api(self, mock_post):
        """Test that embed makes API call."""
        # Mock response with embedding
        mock_response = MagicMock()
        embedding = [0.1, 0.2, 0.3, 0.4]
        mock_response.json.return_value = {"embedding": embedding}
        mock_post.return_value = mock_response

        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        embedder.fit(["hello"])
        result = embedder.embed("test text")

        assert result == embedding
        # Verify API was called with correct parameters
        call_args = mock_post.call_args
        assert "http://127.0.0.1:11434/api/embed" in str(call_args)

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_embed_not_fitted_raises_error(self, mock_post):
        """Test that embed raises error if not fitted."""
        embedder = OllamaEmbedder(model="embeddinggemma:latest")

        with pytest.raises(RuntimeError, match="not fitted"):
            embedder.embed("test")

    def test_ollama_fit_empty_documents_raises_error(self):
        """Test that fit raises error with empty documents."""
        embedder = OllamaEmbedder(model="embeddinggemma:latest")

        with pytest.raises(ValueError, match="At least one document"):
            embedder.fit([])

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_save_and_load(self, mock_post):
        """Test saving and loading Ollama embedder configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Mock response
            mock_response = MagicMock()
            embedding = [0.1] * 768
            mock_response.json.return_value = {"embedding": embedding}
            mock_post.return_value = mock_response

            # Create and fit embedder
            embedder = OllamaEmbedder(model="embeddinggemma:latest")
            embedder.fit(["hello world"])

            # Save embedder
            save_path = Path(tmpdir) / "ollama_embedder.json"
            embedder.save(save_path)

            assert save_path.exists()

            # Verify saved JSON contains expected data
            with open(save_path) as f:
                config = json.load(f)
            assert config["model"] == "embeddinggemma:latest"
            assert config["base_url"] == "http://127.0.0.1:11434"
            assert config["dimension"] == 768

            # Load embedder
            loaded = OllamaEmbedder.load(save_path)
            assert loaded._model == "embeddinggemma:latest"
            assert loaded._dimension == 768
            assert loaded._fitted

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_save_creates_parent_directories(self, mock_post):
        """Test that save creates parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Mock response
            mock_response = MagicMock()
            embedding = [0.1] * 768
            mock_response.json.return_value = {"embedding": embedding}
            mock_post.return_value = mock_response

            embedder = OllamaEmbedder(model="embeddinggemma:latest")
            embedder.fit(["hello"])

            save_path = Path(tmpdir) / "deep" / "nested" / "path" / "embedder.json"
            embedder.save(save_path)

            assert save_path.exists()

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_save_not_fitted_raises_error(self, mock_post):
        """Test that save raises error if not fitted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            embedder = OllamaEmbedder(model="embeddinggemma:latest")
            save_path = Path(tmpdir) / "embedder.json"

            with pytest.raises(RuntimeError, match="not fitted"):
                embedder.save(save_path)

    def test_ollama_load_nonexistent_file_raises_error(self):
        """Test that load raises error for nonexistent file."""
        with pytest.raises(FileNotFoundError):
            OllamaEmbedder.load(Path("/nonexistent/path/embedder.json"))

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_connection_error_handling(self, mock_post):
        """Test handling of connection errors to Ollama server."""
        import requests

        mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")

        embedder = OllamaEmbedder(model="embeddinggemma:latest", base_url="http://invalid:11434")

        with pytest.raises(requests.RequestException, match="Failed to connect"):
            embedder.fit(["hello"])

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_timeout_error_handling(self, mock_post):
        """Test handling of timeout errors."""
        import requests

        mock_post.side_effect = requests.exceptions.Timeout("Request timed out")

        embedder = OllamaEmbedder(model="embeddinggemma:latest")

        with pytest.raises(requests.RequestException, match="timed out"):
            embedder.fit(["hello"])

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_embedding_consistency(self, mock_post):
        """Test that multiple calls produce same embedding."""
        mock_response = MagicMock()
        embedding = [0.1, 0.2, 0.3]
        mock_response.json.return_value = {"embedding": embedding}
        mock_post.return_value = mock_response

        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        embedder.fit(["hello"])

        embed1 = embedder.embed("test")
        embed2 = embedder.embed("test")

        assert embed1 == embed2

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_ollama_call_with_different_texts(self, mock_post):
        """Test embedding different texts."""

        # Setup mock to return different embeddings for different inputs
        def mock_embed(*args, **kwargs):
            response = MagicMock()
            payload = kwargs.get("json", {})
            text = payload.get("input", "")
            # Generate a deterministic but different embedding based on text length
            embedding = [float(len(text))] * 4
            response.json.return_value = {"embedding": embedding}
            response.raise_for_status = MagicMock()
            return response

        mock_post.side_effect = mock_embed

        embedder = OllamaEmbedder(model="embeddinggemma:latest")
        embedder.fit(["hello"])

        embed1 = embedder.embed("a")
        embed2 = embedder.embed("hello world")

        # Different inputs should produce different embeddings (based on our mock)
        assert embed1 != embed2


class TestGetEmbedderFactoryWithOllama:
    """Test the get_embedder factory function with Ollama."""

    def test_get_embedder_ollama(self):
        """Test getting Ollama embedder."""
        embedder_class = get_embedder("ollama")
        assert embedder_class is OllamaEmbedder

    def test_get_embedder_available_models_includes_ollama(self):
        """Test that error message includes ollama model."""
        with pytest.raises(ValueError, match="ollama"):
            get_embedder("invalid")


class TestLoadEmbedderFactoryWithOllama:
    """Test the load_embedder factory function with Ollama."""

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_load_embedder_ollama(self, mock_post):
        """Test loading Ollama embedder."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save Ollama embedder
            mock_response = MagicMock()
            embedding = [0.1] * 768
            mock_response.json.return_value = {"embedding": embedding}
            mock_post.return_value = mock_response

            embedder = OllamaEmbedder(model="embeddinggemma:latest")
            embedder.fit(["hello"])

            save_path = Path(tmpdir) / "embedder.json"
            embedder.save(save_path)

            # Load using factory
            loaded = load_embedder("ollama", save_path)

            assert isinstance(loaded, OllamaEmbedder)
            assert loaded._model == "embeddinggemma:latest"
            assert loaded.dimension == 768


class TestEmbedderIntegrationWithOllama:
    """Integration tests for Ollama embedder."""

    @patch("yaaaalrag.embeddings.ollama.requests.post")
    def test_full_workflow_ollama_fit_save_load(self, mock_post):
        """Test complete Ollama workflow: create, fit, save, load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Mock response
            mock_response = MagicMock()
            embedding = [0.1] * 768
            mock_response.json.return_value = {"embedding": embedding}
            mock_post.return_value = mock_response

            # Create and fit embedder
            embedder = OllamaEmbedder(model="embeddinggemma:latest")
            embedder.fit(["hello world"])

            # Save embedder
            save_path = Path(tmpdir) / "embedder.json"
            embedder.save(save_path)

            # Load embedder using factory
            loaded_embedder = load_embedder("ollama", save_path)

            # Verify loaded embedder has correct properties
            assert loaded_embedder.dimension == 768
