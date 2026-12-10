"""Tests for setup_db.py, run against a real temporary directory and SQLite database."""

import sqlite3
import stat
from unittest.mock import MagicMock, patch

import pytest

from yaaaalrag import config as config_module
from yaaaalrag import setup_db


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point every module-level path at a temporary ~/.yaaaalrag."""
    directory = tmp_path / ".yaaaalrag"
    monkeypatch.setattr(config_module, "CONFIG_DIR", directory)
    monkeypatch.setattr(setup_db, "CONFIG_DIR", directory)
    monkeypatch.setattr(setup_db, "CONFIG_FILE", directory / "config.ini")
    return directory


def _tables(path):
    with sqlite3.connect(path) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}


def _fake_embedder(dimension):
    embedder = MagicMock(dimension=dimension)
    return embedder, MagicMock(return_value=embedder)


def test_first_run_creates_private_config_and_database(config_dir):
    setup_db.main()

    assert stat.S_IMODE(config_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((config_dir / "config.ini").stat().st_mode) == 0o600
    assert "[ingestion]" in (config_dir / "config.ini").read_text()
    assert {"documents", "vec_documents", "embedder_info"} <= _tables(config_dir / "notes.db")


def test_existing_config_is_kept_and_permissions_tightened(config_dir):
    config_dir.mkdir(mode=0o755)
    (config_dir / "config.ini").write_text("[database]\nsqlite_path = custom.db\n")

    setup_db.main()

    assert stat.S_IMODE(config_dir.stat().st_mode) == 0o700
    assert (config_dir / "config.ini").read_text() == "[database]\nsqlite_path = custom.db\n"
    assert (config_dir / "custom.db").exists()


def test_rerun_is_harmless(config_dir):
    setup_db.main()
    setup_db.main()
    assert (config_dir / "notes.db").exists()


@pytest.mark.parametrize(
    ("settings", "expected_args"),
    [
        (
            "model = ollama\nollama_model = nomic\nollama_base_url = http://localhost:1",
            {"model": "nomic", "base_url": "http://localhost:1"},
        ),
        ("model = sbert\nsbert_model = some-model", {"model_name": "some-model"}),
    ],
)
def test_semantic_embedders_are_probed_for_dimension(config_dir, settings, expected_args):
    config_dir.mkdir()
    (config_dir / "config.ini").write_text(f"[embedding]\n{settings}\n")
    embedder, embedder_class = _fake_embedder(16)

    with patch.object(setup_db, "get_embedder", return_value=embedder_class):
        setup_db.main()

    embedder_class.assert_called_once_with(**expected_args)
    embedder.fit.assert_called_once()
    assert (config_dir / "notes.db").exists()


def test_ollama_without_model_creates_no_database(config_dir):
    config_dir.mkdir()
    (config_dir / "config.ini").write_text("[embedding]\nmodel = ollama\n")

    setup_db.main()

    assert not (config_dir / "notes.db").exists()
