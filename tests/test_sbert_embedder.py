"""Tests for the SBERT embedder."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Skip all tests if torch/sentence-transformers dependencies are not available
pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

from yaaaalrag.embeddings.sbert import SBERTEmbedder


@pytest.fixture
def mock_model():
    """Create a mock SentenceTransformer model."""
    model = MagicMock()
    model.encode.return_value = np.array([0.1, 0.2, 0.3] * 128)  # 384-dim
    return model


@pytest.fixture
def embedder(mock_model):
    """Create a fitted SBERTEmbedder with mocked model."""
    with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
        e = SBERTEmbedder(model_name="all-MiniLM-L6-v2")
        e.fit(["sample document"])
    return e


class TestSBERTEmbedderInit:
    def test_default_model_name(self):
        e = SBERTEmbedder()
        assert e._model_name == "all-MiniLM-L6-v2"

    def test_custom_model_name(self):
        e = SBERTEmbedder(model_name="paraphrase-MiniLM-L3-v2")
        assert e._model_name == "paraphrase-MiniLM-L3-v2"

    def test_dimension_before_fit(self):
        e = SBERTEmbedder()
        with pytest.raises(RuntimeError, match="Call fit"):
            _ = e.dimension


class TestSBERTEmbedderFit:
    def test_fit_determines_dimension(self, embedder):
        assert embedder.dimension == 384

    def test_fit_empty_documents(self, mock_model):
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            e = SBERTEmbedder()
            with pytest.raises(ValueError, match="At least one document"):
                e.fit([])


class TestSBERTEmbedderEmbed:
    def test_embed_returns_list(self, embedder):
        result = embedder.embed("test text")
        assert isinstance(result, list)
        assert len(result) == 384

    def test_embed_before_fit(self):
        e = SBERTEmbedder()
        with pytest.raises(RuntimeError, match="not fitted"):
            e.embed("test")


class TestSBERTEmbedderSaveLoad:
    def test_save_creates_json(self, embedder, tmp_path):
        save_path = tmp_path / "sbert_config.json"
        embedder.save(save_path)

        with open(save_path) as f:
            data = json.load(f)
        assert data["model_name"] == "all-MiniLM-L6-v2"
        assert data["dimension"] == 384

    def test_save_before_fit(self, tmp_path):
        e = SBERTEmbedder()
        with pytest.raises(RuntimeError, match="not fitted"):
            e.save(tmp_path / "config.json")

    def test_load(self, embedder, tmp_path, mock_model):
        save_path = tmp_path / "sbert_config.json"
        embedder.save(save_path)

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            loaded = SBERTEmbedder.load(save_path)
        assert loaded.dimension == 384
        assert loaded._model_name == "all-MiniLM-L6-v2"
        assert loaded._fitted is True

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            SBERTEmbedder.load(Path("/nonexistent/path"))

    def test_save_creates_parent_dirs(self, embedder, tmp_path):
        save_path = tmp_path / "nested" / "dir" / "config.json"
        embedder.save(save_path)
        assert save_path.exists()
