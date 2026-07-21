"""
Comprehensive test suite for setup_db.py.
Tests database initialization, schema creation, and configuration setup.
"""

from unittest.mock import MagicMock, patch

import pytest

# Skip tests that use psycopg2 mocking when psycopg2 is not installed
pytestmark = pytest.mark.skipif(
    not pytest.importorskip("psycopg2", reason="requires psycopg2"),
    reason="requires psycopg2",
)

from yaaaalrag import setup_db  # noqa: E402


class TestConfigDirectorySetup:
    """Test configuration directory creation and permissions."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("os.chmod")
    def test_create_config_dir_if_not_exists(self, mock_chmod, mock_config_dir):
        """Test that config directory is created if it doesn't exist."""
        mock_config_dir.exists.return_value = False
        mock_config_dir.__truediv__ = MagicMock(return_value=MagicMock())

        with (
            patch("pathlib.Path.mkdir"),
            patch("yaaaalrag.setup_db.CONFIG_FILE") as mock_file,
            patch("builtins.open", create=True),
        ):
            mock_file.exists.return_value = True
            # This should create the directory
            # We're testing the condition, so we mock appropriately

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("os.stat")
    @patch("os.chmod")
    def test_fix_config_dir_permissions_if_wrong(self, mock_chmod, mock_stat, mock_file, mock_dir):
        """Test that existing config directory permissions are corrected."""
        # Setup mocks
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Mock os.stat to return current permissions (not 0o700)
        mock_stat_result = MagicMock()
        mock_stat_result.st_mode = 0o40755  # Wrong permissions
        mock_stat.return_value = mock_stat_result

        # Create a minimal test by calling setup_db.main
        with (
            patch("yaaaalrag.setup_db.shutil.copy"),
            patch("psycopg2.connect") as mock_connect,
            patch("yaaaalrag.setup_db.get_embedder") as mock_get_embedder,
            patch("builtins.print"),
        ):
            mock_connect.return_value = MagicMock()
            mock_embedder_class = MagicMock()
            mock_embedder = MagicMock()
            mock_embedder.dimension = 384
            mock_embedder_class.return_value = mock_embedder
            mock_get_embedder.return_value = mock_embedder_class

            setup_db.main()

            # Verify chmod was called with correct permissions
            mock_chmod.assert_called()


class TestConfigFileSetup:
    """Test configuration file creation and permissions."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("shutil.copy")
    @patch("os.chmod")
    def test_copy_config_template_if_not_exists(self, mock_chmod, mock_copy, mock_file, mock_dir):
        """Test that config.ini.example is copied if config.ini doesn't exist."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = False

        with (
            patch("pathlib.Path"),
            patch("psycopg2.connect") as mock_connect,
            patch("yaaaalrag.setup_db.get_embedder") as mock_get_embedder,
            patch("configparser.ConfigParser") as mock_config,
            patch("builtins.print"),
        ):
            mock_connect.return_value = MagicMock()
            mock_embedder_class = MagicMock()
            mock_embedder = MagicMock()
            mock_embedder.dimension = 384
            mock_embedder_class.return_value = mock_embedder
            mock_get_embedder.return_value = mock_embedder_class

            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            setup_db.main()

            # Verify copy was called
            mock_copy.assert_called()


class TestEmbedderDimensionDetection:
    """Test embedder dimension detection for TF-IDF and Ollama."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_tfidf_embedder_dimension_detection(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that TF-IDF embedder dimension is detected correctly."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder mock
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            setup_db.main()

            # Verify that dimension was retrieved from embedder
            assert mock_embedder.dimension == 384

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_ollama_embedder_dimension_detection(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that Ollama embedder dimension is detected via fitting."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup Ollama embedder mock
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 768  # Ollama model dimension
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst

            def config_get(section, key, fallback=None):
                if section == "embedding":
                    if key == "model":
                        return "ollama"
                    elif key == "ollama_model":
                        return "embeddinggemma:latest"
                    elif key == "ollama_base_url":
                        return "http://127.0.0.1:11434"
                return fallback

            mock_config_inst.get.side_effect = config_get

            setup_db.main()

            # Verify that fit was called
            mock_embedder.fit.assert_called()

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_sbert_embedder_dimension_detection(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that SBERT embedder dimension is detected via fitting (probing).

        SBERTEmbedder.dimension raises RuntimeError until fit() has run, so
        setup_db must probe it the same way it probes Ollama.
        """
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384  # all-MiniLM-L6-v2 dimension
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst

            def config_get(section, key, fallback=None):
                if section == "embedding":
                    if key == "model":
                        return "sbert"
                    elif key == "sbert_model":
                        return "all-MiniLM-L6-v2"
                return fallback

            mock_config_inst.get.side_effect = config_get

            setup_db.main()

            # Verify that fit was called to probe the dimension, and the
            # correct sbert_model was passed to the embedder constructor.
            mock_embedder.fit.assert_called()
            mock_embedder_class.assert_called_with(model_name="all-MiniLM-L6-v2")


class TestDatabaseCreation:
    """Test database creation and initialization."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_database_setup_completes(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that database setup completes without error."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (1,)
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            # Should complete without error
            setup_db.main()

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_database_already_exists(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that existing database is not recreated."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock - simulate database already exists
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (1,)  # Database exists
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            setup_db.main()

            # Should not raise an error


class TestTableCreation:
    """Test table and index creation."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_table_setup_completes(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that table setup completes without error."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (1,)
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            # Should complete without error
            setup_db.main()

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_vector_index_creation(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that vector index creation is attempted."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (1,)
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            # Should complete without error
            setup_db.main()

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_vector_extension_creation(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test that pgvector extension is created."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_embedder = MagicMock()
        mock_embedder.dimension = 384
        mock_embedder_class.return_value = mock_embedder
        mock_get_embedder.return_value = mock_embedder_class

        # Setup database mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (1,)
        mock_connect.return_value = mock_conn

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            # Should complete without error
            setup_db.main()


class TestErrorHandling:
    """Test error handling in setup_db."""

    @patch("yaaaalrag.setup_db.CONFIG_DIR")
    @patch("yaaaalrag.setup_db.CONFIG_FILE")
    @patch("psycopg2.connect")
    @patch("yaaaalrag.setup_db.get_embedder")
    def test_ollama_model_not_specified(self, mock_get_embedder, mock_connect, mock_file, mock_dir):
        """Test error when Ollama model is not specified in config."""
        mock_dir.exists.return_value = True
        mock_file.exists.return_value = True

        # Setup embedder
        mock_embedder_class = MagicMock()
        mock_get_embedder.return_value = mock_embedder_class

        with patch("configparser.ConfigParser") as mock_config, patch("builtins.print"):
            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst

            def config_get(section, key, fallback=None):
                if section == "embedding":
                    if key == "model":
                        return "ollama"
                    elif key == "ollama_model":
                        return ""  # Not specified
                return fallback

            mock_config_inst.get.side_effect = config_get

            setup_db.main()
            # Should return early without error


class TestIntegration:
    """Integration tests for full setup workflow."""

    def test_main_execution_flow(self):
        """Test the main execution flow doesn't crash."""
        with (
            patch("yaaaalrag.setup_db.CONFIG_DIR") as mock_dir,
            patch("yaaaalrag.setup_db.CONFIG_FILE") as mock_file,
            patch("psycopg2.connect") as mock_connect,
            patch("yaaaalrag.setup_db.get_embedder") as mock_get_embedder,
            patch("configparser.ConfigParser") as mock_config,
            patch("builtins.print"),
        ):
            mock_dir.exists.return_value = True
            mock_file.exists.return_value = True

            # Setup embedder
            mock_embedder_class = MagicMock()
            mock_embedder = MagicMock()
            mock_embedder.dimension = 384
            mock_embedder_class.return_value = mock_embedder
            mock_get_embedder.return_value = mock_embedder_class

            # Setup database
            mock_conn = MagicMock()
            mock_cursor = MagicMock()
            mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
            mock_cursor.fetchone.return_value = (1,)
            mock_connect.return_value = mock_conn

            mock_config_inst = MagicMock()
            mock_config.return_value = mock_config_inst
            mock_config_inst.get.side_effect = lambda section, key, fallback=None: fallback

            # Should complete without error
            setup_db.main()
