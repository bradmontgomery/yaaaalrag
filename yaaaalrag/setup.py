"""Create the configuration file and an empty index."""

from importlib import resources
from pathlib import Path

from yaaaalrag.backends import get_backend
from yaaaalrag.config import CONFIG_DIR, Config
from yaaaalrag.console import say
from yaaaalrag.embeddings import create_embedder
from yaaaalrag.files import atomic_write_text


def ensure_config(config_path: Path) -> bool:
    """Create the config file from the packaged template if there isn't one.

    The file can hold a database password, so it and a newly created directory are private.

    Returns:
        Whether the file was created
    """
    if CONFIG_DIR.is_dir() and config_path.parent == CONFIG_DIR:
        CONFIG_DIR.chmod(0o700)
    if config_path.exists():
        return False
    config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    template = resources.files("yaaaalrag").joinpath("templates/config.ini.example").read_text(encoding="utf-8")
    atomic_write_text(config_path, template)
    return True


def create_index(config: Config) -> None:
    """Create the database and tables for the configured embedder, if they don't exist."""
    get_backend(config).setup_database(create_embedder(config).dimension)


def setup(config_path: Path) -> None:
    """Create whatever is missing: the config file, then the index."""
    if ensure_config(config_path):
        say(f"Created {config_path}", style="green")
    else:
        say(f"Using {config_path}")

    config = Config(config_path)
    config.validate()
    create_index(config)
    say(f"The {config.backend_type} index is ready.", style="green")
    say(f"Next: list your notes directories in {config_path}, then run 'yaaaalrag ingest'.")
