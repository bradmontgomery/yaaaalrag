"""Configuration management for YAAAALRAG."""

import configparser
from pathlib import Path
from typing import overload

# Default configuration values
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
        "vectorizer_path": "vectorizer.pkl",
        "ollama_model": "",
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_timeout": "30",
        "sbert_model": "all-MiniLM-L6-v2",
        "tfidf_max_features": "384",
    },
    "ingestion": {
        "directories": "",
        "extensions": ".md, .txt",
        "chunk_size": "1000",
        "chunk_overlap": "100",
    },
    "retrieval": {
        "hybrid_search": "true",
        "rrf_k": "60",
    },
    "mcp": {
        "server_name": "notes-rag",
    },
    "logging": {
        "log_file": "/tmp/yaaaalrag.log",
    },
}

# Constants
MAX_CONTENT_LENGTH = 8000
DEFAULT_BATCH_SIZE = 100
CONFIG_DIR = Path.home() / ".yaaaalrag"
CONFIG_FILE = CONFIG_DIR / "config.ini"


class Config:
    """Configuration manager."""

    def __init__(self, config_path: Path = CONFIG_FILE):
        """Initialize configuration.

        Args:
            config_path: Path to the configuration file
        """
        self.config_path = config_path
        self._config = configparser.ConfigParser()
        self._load()

    def _load(self) -> None:
        """Load configuration from file."""
        if not self.config_path.exists():
            # If config doesn't exist, we don't error out immediately,
            # but users will likely face issues if they don't setup.
            pass
        self._config.read(self.config_path)

    @overload
    def get(self, section: str, key: str, fallback: str) -> str: ...

    @overload
    def get(self, section: str, key: str, fallback: None = None) -> str | None: ...

    def get(self, section: str, key: str, fallback: str | None = None) -> str | None:
        """Get a configuration value.

        Args:
            section: Configuration section
            key: Configuration key
            fallback: Fallback value if key not found

        Returns:
            Configuration value or fallback
        """
        try:
            return self._config.get(section, key, fallback=fallback)
        except (configparser.NoSectionError, configparser.NoOptionError):
            return fallback

    def get_list(self, section: str, key: str) -> list[str]:
        """Get a multiline configuration value as a list.

        Args:
            section: Configuration section
            key: Configuration key

        Returns:
            List of strings
        """
        value = self.get(section, key, fallback="")
        if not value:
            return []
        return [line.strip() for line in value.strip().split("\n") if line.strip()]

    @property
    def db_connection(self) -> str:
        """Get database connection string."""
        return self.get("database", "connection", DEFAULT_CONFIG["database"]["connection"])

    @property
    def backend_type(self) -> str:
        """Get database backend type with legacy detection.

        Returns:
            Backend type: 'sqlite' or 'postgresql'
        """
        explicit = self.get("database", "backend", None)
        if explicit:
            return explicit

        # Legacy config detection for backward compatibility
        conn = self.get("database", "connection", "")
        if conn:
            # If connection string exists without explicit backend, assume PostgreSQL
            import logging

            logging.warning(
                "Detected PostgreSQL connection string without explicit backend field. "
                "Add 'backend = postgresql' to [database] section in config.ini"
            )
            return "postgresql"

        return DEFAULT_CONFIG["database"]["backend"]

    @property
    def sqlite_path(self) -> Path:
        """Get absolute path to SQLite database file."""
        rel_path = self.get("database", "sqlite_path", DEFAULT_CONFIG["database"]["sqlite_path"])
        if Path(rel_path).is_absolute():
            return Path(rel_path)
        return CONFIG_DIR / rel_path

    @property
    def vector_quantization(self) -> str:
        """Get vector quantization type for SQLite backend.

        Returns:
            Quantization type: 'none', 'int8', or 'binary'
        """
        quant = self.get("database", "vector_quantization", DEFAULT_CONFIG["database"]["vector_quantization"])
        valid_types = ["none", "int8", "binary"]
        if quant not in valid_types:
            import logging

            logging.warning(
                f"Invalid vector_quantization '{quant}'. Must be one of: {', '.join(valid_types)}. Using 'none'."
            )
            return "none"
        return quant

    @property
    def vector_index(self) -> str:
        """Get PostgreSQL vector index type.

        Returns:
            Index type: 'none' (exact sequential scan, recommended below ~100K rows)
            or 'ivfflat'
        """
        index_type = self.get("database", "vector_index", DEFAULT_CONFIG["database"]["vector_index"])
        valid_types = ["none", "ivfflat"]
        if index_type not in valid_types:
            import logging

            logging.warning(
                f"Invalid vector_index '{index_type}'. Must be one of: {', '.join(valid_types)}. Using 'none'."
            )
            return "none"
        return index_type

    @property
    def embedder_model(self) -> str:
        """Get embedder model name."""
        return self.get("embedding", "model", DEFAULT_CONFIG["embedding"]["model"])

    @property
    def embedder_path(self) -> Path:
        """Get absolute path to embedder file."""
        rel_path = self.get("embedding", "vectorizer_path", DEFAULT_CONFIG["embedding"]["vectorizer_path"])
        return CONFIG_DIR / rel_path

    @property
    def ollama_model(self) -> str:
        """Get Ollama model name."""
        return self.get("embedding", "ollama_model", DEFAULT_CONFIG["embedding"]["ollama_model"])

    @property
    def sbert_model(self) -> str:
        """Get sentence-transformers model name."""
        return self.get("embedding", "sbert_model", DEFAULT_CONFIG["embedding"]["sbert_model"])

    @property
    def tfidf_max_features(self) -> int:
        """Get maximum vocabulary size (and vector dimension) for the TF-IDF embedder."""
        raw = self.get("embedding", "tfidf_max_features", DEFAULT_CONFIG["embedding"]["tfidf_max_features"])
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(DEFAULT_CONFIG["embedding"]["tfidf_max_features"])
        return value if value > 0 else int(DEFAULT_CONFIG["embedding"]["tfidf_max_features"])

    @property
    def ollama_base_url(self) -> str:
        """Get Ollama base URL."""
        return self.get("embedding", "ollama_base_url", DEFAULT_CONFIG["embedding"]["ollama_base_url"])

    @property
    def ingestion_directories(self) -> list[str]:
        """Get list of directories to ingest."""
        return self.get_list("ingestion", "directories")

    @property
    def ingestion_extensions(self) -> list[str]:
        """Get list of file extensions to ingest.

        Returns extensions as a list of lowercase strings with leading dots
        (e.g., ['.md', '.txt', '.pdf']).
        """
        raw = self.get("ingestion", "extensions", DEFAULT_CONFIG["ingestion"]["extensions"])
        if not raw:
            return [".md", ".txt"]
        extensions = []
        for ext in raw.replace(",", " ").split():
            ext = ext.strip().lower()
            if ext and not ext.startswith("."):
                ext = f".{ext}"
            if ext:
                extensions.append(ext)
        return extensions

    @property
    def chunk_size(self) -> int:
        """Get chunk size in characters for document chunking.

        Note: this is a character count, not a token count (no tokenizer
        dependency). ~1000 chars roughly approximates SBERT's 256-token limit.
        A value of 0 disables chunking (one row per document, legacy behavior).
        """
        raw = self.get("ingestion", "chunk_size", DEFAULT_CONFIG["ingestion"]["chunk_size"])
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(DEFAULT_CONFIG["ingestion"]["chunk_size"])
        return max(value, 0)

    @property
    def chunk_overlap(self) -> int:
        """Get chunk overlap in characters for document chunking."""
        raw = self.get("ingestion", "chunk_overlap", DEFAULT_CONFIG["ingestion"]["chunk_overlap"])
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(DEFAULT_CONFIG["ingestion"]["chunk_overlap"])
        return max(value, 0)

    @property
    def hybrid_search(self) -> bool:
        """Get whether hybrid (dense + BM25 lexical) search is enabled."""
        raw = self.get("retrieval", "hybrid_search", DEFAULT_CONFIG["retrieval"]["hybrid_search"])
        return str(raw).strip().lower() in ("true", "1", "yes", "on")

    @property
    def rrf_k(self) -> int:
        """Get the k constant used in Reciprocal Rank Fusion."""
        raw = self.get("retrieval", "rrf_k", DEFAULT_CONFIG["retrieval"]["rrf_k"])
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(DEFAULT_CONFIG["retrieval"]["rrf_k"])
        return value if value > 0 else int(DEFAULT_CONFIG["retrieval"]["rrf_k"])

    @property
    def log_file(self) -> Path:
        """Get log file path."""
        return Path(self.get("logging", "log_file", DEFAULT_CONFIG["logging"]["log_file"]))

    @property
    def server_name(self) -> str:
        """Get MCP server name."""
        return self.get("mcp", "server_name", DEFAULT_CONFIG["mcp"]["server_name"])


# Global config instance
config = Config()
