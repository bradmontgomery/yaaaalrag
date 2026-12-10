"""End-to-end checks with real files, TF-IDF and SQLite. Nothing is mocked."""

import pytest

from yaaaalrag import config as config_module
from yaaaalrag import ingest_notes
from yaaaalrag.backends import get_backend
from yaaaalrag.config import Config
from yaaaalrag.query_notes import run_query


@pytest.fixture
def notes(tmp_path):
    directory = tmp_path / "notes"
    directory.mkdir()
    (directory / "aws.md").write_text("# AWS\nHow to deploy services to aws")
    (directory / "bread.md").write_text("# Bread\nFeeding a sourdough starter")
    return directory


@pytest.fixture
def config_path(tmp_path, notes, monkeypatch):
    path = tmp_path / "config.ini"
    path.write_text(
        f"[database]\nsqlite_path = {tmp_path}/notes.db\n"
        f"[embedding]\nvectorizer_path = {tmp_path}/embedder\n"
        f"[ingestion]\ndirectories =\n    {notes}\n"
    )
    config = Config(path)
    monkeypatch.setattr(ingest_notes, "config", config)
    get_backend("sqlite", config).setup_database(384)
    return path


def test_the_suite_never_uses_the_real_home(real_home):
    assert real_home not in config_module.CONFIG_DIR.parents


def test_ingest_then_search(config_path):
    ingest_notes.main()
    assert run_query("sourdough", 5, config_path).splitlines()[0].endswith("bread.md")
    assert run_query("deploy aws", 1, config_path).count("File: ") == 1


def test_modified_and_deleted_files_are_picked_up(config_path, notes):
    ingest_notes.main()
    (notes / "bread.md").unlink()
    (notes / "aws.md").write_text("# Azure\nNow we use azure")
    ingest_notes.main()

    output = run_query("azure", 5, config_path)
    assert "azure" in output
    assert "bread.md" not in output
