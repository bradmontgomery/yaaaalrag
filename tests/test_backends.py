"""Tests for database backend registry and factory."""

import sys
from unittest.mock import MagicMock

import pytest

from yaaaalrag.backends import get_backend


@pytest.fixture
def mock_config():
    """Mock configuration object."""
    config = MagicMock()
    config.backend_type = "sqlite"
    config.sqlite_path = "/tmp/test.db"
    config.vector_quantization = "none"
    config.db_connection = ""
    return config


def test_get_backend_sqlite(mock_config):
    """Test SQLite backend instantiation."""
    from yaaaalrag.backends.sqlite import SQLiteBackend

    mock_config.backend_type = "sqlite"
    backend = get_backend("sqlite", mock_config)
    assert isinstance(backend, SQLiteBackend)


def test_get_backend_postgresql(mock_config):
    """Test PostgreSQL backend instantiation."""
    from yaaaalrag.backends.postgresql import PostgreSQLBackend

    mock_config.backend_type = "postgresql"
    mock_config.db_connection = "dbname=test"
    backend = get_backend("postgresql", mock_config)
    assert isinstance(backend, PostgreSQLBackend)


def test_get_backend_unknown(mock_config):
    """Test unknown backend raises ValueError."""
    with pytest.raises(ValueError, match="Unknown backend: mongodb"):
        get_backend("mongodb", mock_config)


def test_get_backend_error_message_includes_available(mock_config):
    """Test error message includes available backends."""
    with pytest.raises(ValueError, match="Available: sqlite, postgresql"):
        get_backend("invalid", mock_config)


def test_get_backend_postgresql_without_driver(mock_config, monkeypatch):
    """A missing psycopg2 gives an actionable error, and doesn't affect SQLite."""
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    monkeypatch.delitem(sys.modules, "yaaaalrag.backends.postgresql", raising=False)

    with pytest.raises(ImportError, match="requires psycopg2"):
        get_backend("postgresql", mock_config)
    assert get_backend("sqlite", mock_config) is not None
