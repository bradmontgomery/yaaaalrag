"""Empty or rebuild the index. Source documents are never touched."""

from yaaaalrag.backends import get_backend
from yaaaalrag.config import Config
from yaaaalrag.embeddings import create_embedder


def reset(config: Config, *, recreate: bool = False) -> None:
    """Remove everything from the index, along with the fitted embedder.

    Args:
        config: Configuration
        recreate: Also drop and recreate the tables. Needed after changing the embedder, its
            dimension or the quantization, and when upgrading from an incompatible version
    """
    backend = get_backend(config)
    # Find the dimension first: if the model isn't available, fail before deleting anything
    dimension = create_embedder(config).dimension if recreate else None

    conn = backend.connect()
    try:
        if recreate:
            backend.drop_all(conn)
        else:
            backend.truncate_documents(conn)
    finally:
        backend.close(conn)

    if dimension is not None:
        backend.setup_database(dimension)
    config.embedder_path.unlink(missing_ok=True)
