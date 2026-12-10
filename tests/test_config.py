"""Tests for configuration parsing."""

from importlib import resources
from pathlib import Path

import pytest

from yaaaalrag.config import CONFIG_DIR, DEFAULT_CONFIG, Config
from yaaaalrag.errors import ConfigError


@pytest.fixture
def load(tmp_path):
    def _load(text):
        path = tmp_path / "config.ini"
        path.write_text(text, encoding="utf-8")
        return Config(path)

    return _load


def test_the_suite_never_uses_the_real_home(real_home):
    assert not CONFIG_DIR.is_relative_to(real_home)


def test_missing_file_gives_valid_defaults(tmp_path):
    config = Config(tmp_path / "missing.ini")
    config.validate()
    assert (config.backend_type, config.embedder_model, config.model_identifier) == ("sqlite", "tfidf", "tfidf")
    assert config.ingestion_directories == []
    assert config.git_pull is False


def test_template_is_valid_and_matches_the_defaults():
    template = resources.files("yaaaalrag").joinpath("templates/config.ini.example")
    config = Config(Path(str(template)))
    config.validate()
    assert config.unknown_settings() == []
    for section in config._config.sections():
        for key, value in config._config[section].items():
            if key != "directories":
                assert value == DEFAULT_CONFIG[section][key], f"[{section}] {key}"


def test_paths_are_relative_to_the_file_and_expand_home(load, tmp_path):
    config = load(
        "[database]\nsqlite_path = sub/my.db\n[embedding]\nvectorizer_path = /abs/e.json\n"
        "[ingestion]\ndirectories =\n    ~/notes\n    My Notes, #1\n"
    )
    assert config.sqlite_path == tmp_path / "sub/my.db"
    assert config.embedder_path == Path("/abs/e.json")
    assert config.ingestion_directories == [Path.home() / "notes", tmp_path / "My Notes, #1"]


def test_percent_signs_are_literal(load):
    assert load("[database]\nconnection = password=a%b%%c\n").db_connection == "password=a%b%%c"


def test_connection_without_backend_means_postgresql(load):
    assert load("[database]\nconnection = dbname=x\n").backend_type == "postgresql"
    assert load("[database]\nbackend = sqlite\nconnection = dbname=x\n").backend_type == "sqlite"


def test_extensions_are_normalized(load):
    assert load("[ingestion]\nextensions = MD, .Txt pdf\n").ingestion_extensions == [".md", ".txt", ".pdf"]


@pytest.mark.parametrize(
    ("section", "setting", "message"),
    [
        ("ingestion", "chunk_size = 0  # off", "chunk_size must be.*Comments must be on their own line"),
        ("database", "vector_quantization = int8 ; small", "vector_quantization must be one of.*own line"),
        ("ingestion", "chunk_overlap = -1", "at least 0"),
        ("embedding", "tfidf_max_features = lots", "at least 1, not 'lots'"),
        ("embedding", "model = gpt", "one of tfidf, sbert, ollama"),
        ("retrieval", "hybrid_search = maybe", "true or false"),
        ("ingestion", "extensions =", "extensions must be"),
        ("database", "backend = mongodb", "one of sqlite, postgresql"),
    ],
)
def test_invalid_values_are_errors_not_silent_defaults(load, section, setting, message):
    with pytest.raises(ConfigError, match=message):
        load(f"[{section}]\n{setting}\n").validate()


@pytest.mark.parametrize("text", ["no section", "[a]\nx = 1\nx = 2\n"])
def test_unparseable_files(load, text):
    with pytest.raises(ConfigError, match="Can't read"):
        load(text)


def test_unknown_settings_are_listed(load):
    config = load("[ingestion]\ndirectorys = x\n[other]\na = 1\n")
    assert config.unknown_settings() == ["[ingestion] directorys", "[other] a"]
