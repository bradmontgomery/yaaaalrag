"""Configuration management for YAAAALRAG."""

import configparser
from pathlib import Path

from yaaaalrag.errors import ConfigError

# Every supported setting and its default
DEFAULT_CONFIG: dict[str, dict[str, str]] = {
    "database": {
        "backend": "sqlite",
        "sqlite_path": "notes.db",
        "vector_quantization": "none",
        "connection": "",
        "vector_index": "none",
    },
    "embedding": {
        "model": "tfidf",
        "vectorizer_path": "embedder.json",
        "tfidf_max_features": "384",
        "sbert_model": "all-MiniLM-L6-v2",
        "ollama_model": "",
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_timeout": "30",
    },
    "ingestion": {
        "directories": "",
        "extensions": ".md, .txt",
        "chunk_size": "1000",
        "chunk_overlap": "100",
        "max_file_size_mb": "50",
        "git_pull": "false",
    },
    "retrieval": {
        "hybrid_search": "true",
        "rrf_k": "60",
    },
    "mcp": {
        "server_name": "notes-rag",
    },
    "logging": {
        "log_file": "yaaaalrag.log",
        "level": "info",
    },
}

CONFIG_DIR = Path.home() / ".yaaaalrag"
CONFIG_FILE = CONFIG_DIR / "config.ini"


class Config:
    """Settings read from config.ini, falling back to defaults.

    Invalid values raise ConfigError when they're read, rather than being replaced by a default
    the user didn't ask for. Relative paths are resolved against the config file's directory.
    """

    def __init__(self, config_path: Path = CONFIG_FILE) -> None:
        """Read the configuration. A missing file means every setting has its default.

        Raises:
            ConfigError: If the file can't be read or parsed
        """
        self.config_path = config_path
        # Without interpolation, '%' is an ordinary character in passwords and paths
        self._config = configparser.ConfigParser(interpolation=None)
        try:
            self._config.read(config_path, encoding="utf-8")
        except (configparser.Error, OSError, UnicodeDecodeError) as e:
            raise ConfigError(f"Can't read {config_path}: {e}") from e

    def validate(self) -> None:
        """Read every setting, so that a mistake in any of them is reported up front.

        Raises:
            ConfigError: On the first invalid setting
        """
        for name, attribute in vars(type(self)).items():
            if isinstance(attribute, property):
                getattr(self, name)

    def unknown_settings(self) -> list[str]:
        """Return settings in the file that don't exist, which are usually typos."""
        return [
            f"[{section}] {key}"
            for section in self._config.sections()
            for key in self._config[section]
            if key not in DEFAULT_CONFIG.get(section, {})
        ]

    def _get(self, section: str, key: str) -> str:
        return self._config.get(section, key, fallback=DEFAULT_CONFIG[section][key]).strip()

    def _error(self, section: str, key: str, expected: str) -> ConfigError:
        value = self._get(section, key)
        hint = " Comments must be on their own line." if "#" in value or ";" in value else ""
        return ConfigError(f"{self.config_path}: [{section}] {key} must be {expected}, not {value!r}.{hint}")

    def _get_choice(self, section: str, key: str, choices: tuple[str, ...]) -> str:
        value = self._get(section, key).lower()
        if value not in choices:
            raise self._error(section, key, f"one of {', '.join(choices)}")
        return value

    def _get_int(self, section: str, key: str, minimum: int) -> int:
        try:
            value = int(self._get(section, key))
        except ValueError:
            value = minimum - 1
        if value < minimum:
            raise self._error(section, key, f"a whole number of at least {minimum}")
        return value

    def _get_bool(self, section: str, key: str) -> bool:
        value = self._config.BOOLEAN_STATES.get(self._get(section, key).lower())
        if value is None:
            raise self._error(section, key, "true or false")
        return value

    def _get_path(self, section: str, key: str) -> Path:
        return self.config_path.parent / Path(self._get(section, key)).expanduser()

    @property
    def backend_type(self) -> str:
        """Database backend: 'sqlite' or 'postgresql'."""
        # Configs written before there was a choice have a connection string and no backend
        if not self._config.has_option("database", "backend") and self.db_connection:
            return "postgresql"
        return self._get_choice("database", "backend", ("sqlite", "postgresql"))

    @property
    def db_connection(self) -> str:
        """PostgreSQL connection string."""
        return self._get("database", "connection")

    @property
    def sqlite_path(self) -> Path:
        """Path of the SQLite database."""
        return self._get_path("database", "sqlite_path")

    @property
    def vector_quantization(self) -> str:
        """How SQLite stores vectors: 'none', 'int8' or 'binary'."""
        return self._get_choice("database", "vector_quantization", ("none", "int8", "binary"))

    @property
    def vector_index(self) -> str:
        """PostgreSQL vector index: 'none' (exact scan) or 'ivfflat'."""
        return self._get_choice("database", "vector_index", ("none", "ivfflat"))

    @property
    def embedder_model(self) -> str:
        """Embedder: 'tfidf', 'sbert' or 'ollama'."""
        return self._get_choice("embedding", "model", ("tfidf", "sbert", "ollama"))

    @property
    def model_identifier(self) -> str:
        """Name of the model the embedder uses, recorded in the index."""
        return {"sbert": self.sbert_model, "ollama": self.ollama_model}.get(self.embedder_model, "tfidf")

    @property
    def embedder_path(self) -> Path:
        """Where the fitted TF-IDF embedder is saved."""
        return self._get_path("embedding", "vectorizer_path")

    @property
    def tfidf_max_features(self) -> int:
        """Maximum TF-IDF vocabulary size, which is also the vector dimension."""
        return self._get_int("embedding", "tfidf_max_features", 1)

    @property
    def sbert_model(self) -> str:
        """sentence-transformers model name."""
        return self._get("embedding", "sbert_model")

    @property
    def ollama_model(self) -> str:
        """Ollama model name."""
        return self._get("embedding", "ollama_model")

    @property
    def ollama_base_url(self) -> str:
        """Address of the Ollama server."""
        return self._get("embedding", "ollama_base_url")

    @property
    def ollama_timeout(self) -> int:
        """Seconds to wait for Ollama."""
        return self._get_int("embedding", "ollama_timeout", 1)

    @property
    def ingestion_directories(self) -> list[Path]:
        """Directories to index, one per line in the file."""
        lines = (line.strip() for line in self._get("ingestion", "directories").splitlines())
        return [self.config_path.parent / Path(line).expanduser() for line in lines if line]

    @property
    def ingestion_extensions(self) -> list[str]:
        """File extensions to index, in lowercase with a leading dot."""
        names = self._get("ingestion", "extensions").replace(",", " ").lower().split()
        if not names:
            raise self._error("ingestion", "extensions", "a list such as '.md, .txt'")
        return [name if name.startswith(".") else f".{name}" for name in names]

    @property
    def chunk_size(self) -> int:
        """Chunk size in characters. 0 stores each document as a single row."""
        return self._get_int("ingestion", "chunk_size", 0)

    @property
    def chunk_overlap(self) -> int:
        """Characters of trailing context repeated at the start of the next chunk."""
        return self._get_int("ingestion", "chunk_overlap", 0)

    @property
    def max_file_size(self) -> int:
        """Largest file to index, in bytes."""
        return self._get_int("ingestion", "max_file_size_mb", 1) * 1024 * 1024

    @property
    def git_pull(self) -> bool:
        """Whether to update ingestion directories that are git repositories first."""
        return self._get_bool("ingestion", "git_pull")

    @property
    def hybrid_search(self) -> bool:
        """Whether to combine vector search with keyword search."""
        return self._get_bool("retrieval", "hybrid_search")

    @property
    def rrf_k(self) -> int:
        """The k constant used in Reciprocal Rank Fusion."""
        return self._get_int("retrieval", "rrf_k", 1)

    @property
    def server_name(self) -> str:
        """MCP server name."""
        return self._get("mcp", "server_name")

    @property
    def log_file(self) -> Path:
        """Path of the MCP server's log."""
        return self._get_path("logging", "log_file")

    @property
    def log_level(self) -> str:
        """Log level. Search queries are only logged at 'debug'."""
        return self._get_choice("logging", "level", ("debug", "info", "warning", "error"))
