"""What an index was built with, and whether it can be used with the current settings.

Vectors from different embedders, or from differently fitted TF-IDF vocabularies, are not
comparable even when their dimensions match. Every index therefore records its origin, and
ingestion and search both check it before doing anything.
"""

from dataclasses import dataclass

from yaaaalrag.config import Config
from yaaaalrag.errors import IndexMismatchError, IndexNotReadyError

# Bump when the stored schema changes. Indexes are rebuilt from source files, never migrated.
SCHEMA_VERSION = 1

REBUILD_HINT = "Run 'yaaaalrag reset --recreate' and then 'yaaaalrag ingest' to rebuild it from your files."


@dataclass(frozen=True)
class IndexInfo:
    """Origin of the vectors in an index. The embedder fields are None until the first ingest."""

    schema_version: int
    dimension: int
    quantization: str = "none"
    embedder: str | None = None
    model: str | None = None
    fingerprint: str | None = None
    updated_at: str | None = None


def outdated_index_error() -> IndexNotReadyError:
    """Error for an index created by an incompatible version of yaaaalrag."""
    return IndexNotReadyError(f"This index was created by an older version of yaaaalrag. {REBUILD_HINT}")


def missing_index_error() -> IndexNotReadyError:
    """Error for a database that hasn't been set up."""
    return IndexNotReadyError("The index hasn't been created yet. Run 'yaaaalrag setup' first.")


def check_compatible(info: IndexInfo, config: Config) -> None:
    """Refuse to mix an index with settings it wasn't built for.

    Raises:
        IndexNotReadyError: If the index schema is from another version
        IndexMismatchError: If the embedder, dimension or quantization differ
    """
    if info.schema_version != SCHEMA_VERSION:
        raise outdated_index_error()

    if info.embedder is not None and (info.embedder, info.model) != (config.embedder_model, config.model_identifier):
        raise IndexMismatchError(
            f"Embedder mismatch: this index was built with '{info.embedder}' (model: {info.model}), but config.ini "
            f"specifies '{config.embedder_model}' (model: {config.model_identifier}). Restore the old setting, or "
            f"switch embedders: {REBUILD_HINT}"
        )
    if config.embedder_model == "tfidf" and info.dimension != config.tfidf_max_features:
        raise IndexMismatchError(
            f"This index stores {info.dimension}-dimension vectors, but tfidf_max_features is "
            f"{config.tfidf_max_features}. {REBUILD_HINT}"
        )
    if config.backend_type == "sqlite" and info.quantization != config.vector_quantization:
        raise IndexMismatchError(
            f"This index uses vector_quantization = {info.quantization}, but config.ini specifies "
            f"{config.vector_quantization}. {REBUILD_HINT}"
        )
