"""Tests for database backend registry and factory."""

from unittest.mock import MagicMock

import pytest

try:
    import psycopg2  # noqa: F401

    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False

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


@pytest.mark.skipif(not HAS_PSYCOPG2, reason="psycopg2 not installed")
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
    expected = "Available: sqlite"
    if HAS_PSYCOPG2:
        expected = "Available: sqlite, postgresql"
    with pytest.raises(ValueError, match=expected):
        get_backend("invalid", mock_config)
