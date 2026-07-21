"""Tests for reset_db.py (truncate/recreate CLI tool)."""

from unittest.mock import MagicMock, patch

import pytest

from yaaaalrag import reset_db


@pytest.fixture
def mock_config():
    with patch("yaaaalrag.reset_db.config") as mock_cfg:
        mock_cfg.backend_type = "sqlite"
        mock_cfg.embedder_model = "tfidf"
        mock_cfg.tfidf_max_features = 384
        mock_cfg.ollama_model = ""
        mock_cfg.sbert_model = "all-MiniLM-L6-v2"
        mock_cfg.embedder_path = MagicMock()
        mock_cfg.embedder_path.exists.return_value = True
        yield mock_cfg


@pytest.fixture
def mock_backend():
    with patch("yaaaalrag.reset_db.get_backend") as mock_get_backend:
        backend = MagicMock()
        conn = MagicMock()
        backend.connect.return_value = conn
        mock_get_backend.return_value = backend
        yield backend, conn


def test_truncate_aborts_without_confirmation(mock_config, mock_backend):
    backend, _ = mock_backend
    with patch("builtins.input", return_value="no"), patch("builtins.print"):
        exit_code = reset_db.main([])

    assert exit_code == 1
    backend.truncate_documents.assert_not_called()


def test_truncate_proceeds_with_yes_input(mock_config, mock_backend):
    backend, conn = mock_backend
    with patch("builtins.input", return_value="yes"), patch("builtins.print"):
        exit_code = reset_db.main([])

    assert exit_code == 0
    backend.truncate_documents.assert_called_once_with(conn)
    backend.setup_database.assert_not_called()


def test_truncate_with_yes_flag_skips_prompt(mock_config, mock_backend):
    backend, conn = mock_backend
    with patch("builtins.input") as mock_input, patch("builtins.print"):
        exit_code = reset_db.main(["--yes"])

    assert exit_code == 0
    mock_input.assert_not_called()
    backend.truncate_documents.assert_called_once_with(conn)


def test_recreate_drops_and_rebuilds_schema(mock_config, mock_backend):
    backend, conn = mock_backend

    mock_embedder_class = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.dimension = 384
    mock_embedder_class.return_value = mock_embedder

    with (
        patch("yaaaalrag.reset_db.get_embedder", return_value=mock_embedder_class),
        patch("builtins.print"),
    ):
        exit_code = reset_db.main(["--recreate", "--yes"])

    assert exit_code == 0
    backend.drop_all.assert_called_once_with(conn)
    backend.setup_database.assert_called_once_with(384)
    backend.truncate_documents.assert_not_called()


def test_truncate_and_recreate_are_mutually_exclusive(mock_config, mock_backend):
    with pytest.raises(SystemExit):
        reset_db.main(["--truncate", "--recreate"])


def test_default_deletes_vectorizer_artifact(mock_config, mock_backend):
    with patch("builtins.input", return_value="yes"), patch("builtins.print"):
        reset_db.main([])

    mock_config.embedder_path.unlink.assert_called_once()


def test_keep_vectorizer_flag_preserves_artifact(mock_config, mock_backend):
    with patch("builtins.input", return_value="yes"), patch("builtins.print"):
        reset_db.main(["--keep-vectorizer"])

    mock_config.embedder_path.unlink.assert_not_called()


def test_vectorizer_not_deleted_if_missing(mock_config, mock_backend):
    mock_config.embedder_path.exists.return_value = False
    with patch("builtins.input", return_value="yes"), patch("builtins.print"):
        reset_db.main([])

    mock_config.embedder_path.unlink.assert_not_called()


def test_recreate_probes_sbert_dimension(mock_config, mock_backend):
    backend, conn = mock_backend
    mock_config.embedder_model = "sbert"

    mock_embedder_class = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.dimension = 384
    mock_embedder_class.return_value = mock_embedder

    with (
        patch("yaaaalrag.reset_db.get_embedder", return_value=mock_embedder_class),
        patch("builtins.print"),
    ):
        exit_code = reset_db.main(["--recreate", "--yes"])

    assert exit_code == 0
    mock_embedder_class.assert_called_once_with(model_name="all-MiniLM-L6-v2")
    mock_embedder.fit.assert_called_once()
    backend.setup_database.assert_called_once_with(384)


def test_recreate_ollama_missing_model_raises(mock_config, mock_backend):
    mock_config.embedder_model = "ollama"
    mock_config.ollama_model = ""

    mock_embedder_class = MagicMock()

    with (
        patch("yaaaalrag.reset_db.get_embedder", return_value=mock_embedder_class),
        patch("builtins.print"),
        pytest.raises(ValueError, match="ollama_model"),
    ):
        reset_db.main(["--recreate", "--yes"])
