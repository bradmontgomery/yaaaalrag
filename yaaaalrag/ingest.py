"""Index documents, updating only what changed and never leaving the index half-updated."""

import json
import os
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from yaaaalrag.backends import Chunk, VectorDatabase, get_backend
from yaaaalrag.chunking import chunk_text
from yaaaalrag.config import Config
from yaaaalrag.console import say, warn
from yaaaalrag.embeddings import Embedder, TfidfEmbedder, create_embedder, load_embedder
from yaaaalrag.errors import IndexMismatchError, IndexNotReadyError, IngestError, YaaaalragError
from yaaaalrag.index_info import REBUILD_HINT, IndexInfo, check_compatible
from yaaaalrag.scan import Document, ScanResult, check_directories, scan

# Limit on the stored and embedded text of a document when chunking is turned off
MAX_CONTENT_LENGTH = 8000


@dataclass
class IngestResult:
    """What an ingest did."""

    added: int = 0
    modified: int = 0
    deleted: int = 0
    failed: int = 0

    @property
    def changed(self) -> bool:
        """Whether the index needed an update."""
        return bool(self.added or self.modified or self.deleted)


def update_repos(directories: list[Path]) -> None:
    """Fast-forward the directories that are git repositories. Failures only produce a warning."""
    for directory in directories:
        if not (directory / ".git").exists():
            continue
        try:
            result = subprocess.run(
                ["git", "pull", "--ff-only"],
                cwd=directory,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            warn(f"Couldn't update {directory}: {e}")
            continue
        if result.returncode == 0:
            say(f"Updated {directory}")
        else:
            warn(f"Couldn't update {directory}: {result.stderr.strip()}")


def split_document(content: str, config: Config) -> list[str]:
    """Split a document into the pieces that are stored and embedded."""
    if config.chunk_size == 0:
        return [content[:MAX_CONTENT_LENGTH]]
    return chunk_text(content, config.chunk_size, config.chunk_overlap)


def build_chunks(document: Document, config: Config, embedder: Embedder) -> list[Chunk]:
    """Chunk and embed a whole document, so that it's stored completely or not at all."""
    pieces = split_document(document.content, config)
    metadata = {"size": len(document.content), "file_type": Path(document.path).suffix.lower()}
    return [
        Chunk(
            document.path,
            piece,
            document.content_hash,
            embedding,
            json.dumps({**metadata, "chunk_index": i, "chunk_count": len(pieces)}),
        )
        for i, (piece, embedding) in enumerate(zip(pieces, embedder.embed_many(pieces), strict=True))
    ]


def ingest(config: Config, *, allow_empty: bool = False) -> IngestResult:
    """Bring the index up to date with the files on disk.

    Args:
        config: Configuration
        allow_empty: Permit a run that would remove every document from the index

    Raises:
        YaaaalragError: If ingestion is refused. The index is left unchanged
    """
    backend = get_backend(config)
    conn = backend.connect()
    try:
        info = backend.get_index_info(conn)
        check_compatible(info, config)

        check_directories(config.ingestion_directories)
        if config.git_pull:
            update_repos(config.ingestion_directories)

        say("Reading documents...")
        found = scan(config)
        indexed = backend.get_existing_hashes(conn)
        changed = [d for d in found.documents if indexed.get(d.path) != d.content_hash]
        present = {d.path for d in found.documents}
        deleted = [p for p in indexed if p not in present and not found.may_still_exist(p)]

        if indexed and len(deleted) == len(indexed) and not found.documents and not allow_empty:
            raise IngestError(
                f"This would remove all {len(indexed)} documents from the index, because none were found on disk. "
                "Nothing was changed. If that's intended, use --allow-empty."
            )

        modified = sum(d.path in indexed for d in changed)
        result = IngestResult(added=len(changed) - modified, modified=modified, deleted=len(deleted))
        info = replace(info, embedder=config.embedder_model, model=config.model_identifier)
        if config.embedder_model == "tfidf":
            _ingest_tfidf(config, backend, conn, info, found, indexed, result)
        else:
            _ingest_incremental(config, backend, conn, info, changed, deleted, result)
        return result
    finally:
        backend.close(conn)


def _ingest_tfidf(
    config: Config,
    backend: VectorDatabase,
    conn: Any,
    info: IndexInfo,
    found: ScanResult,
    indexed: dict[str, str],
    result: IngestResult,
) -> None:
    """Refit TF-IDF and rebuild every vector, in a single transaction.

    Word weights depend on the whole corpus, so any change makes all existing vectors stale.
    """
    if not result.changed:
        try:
            if not indexed or load_embedder(config).fingerprint == info.fingerprint:
                return
        except IndexNotReadyError:
            pass  # missing or outdated file: rebuild it
        say("The saved embedder doesn't match the index. Rebuilding...")

    # Files that can't be read right now keep the text already in the index
    read = {d.path for d in found.documents}
    kept = [
        chunk
        for path in indexed
        if path not in read and found.may_still_exist(path)
        for chunk in backend.get_chunks(conn, path)
    ]

    if not found.documents and not kept:
        backend.apply_changes(conn, replace(info, embedder=None, model=None, fingerprint=None), replace_all=True)
        return

    embedder = TfidfEmbedder(max_features=config.tfidf_max_features)
    say(f"Indexing {len(found.documents)} documents...")
    embedder.fit(_texts(config, found.documents, (chunk.content for chunk in kept)))

    def rows() -> Iterator[Chunk]:
        for document in found.documents:
            yield from build_chunks(document, config, embedder)
        for chunk in kept:
            [embedding] = embedder.embed_many([chunk.content])
            yield Chunk(chunk.file_path, chunk.content, chunk.content_hash, embedding, chunk.metadata)

    # If the process dies between these two steps, the fingerprints disagree: searches are
    # refused and the next ingest rebuilds.
    backend.apply_changes(conn, replace(info, fingerprint=embedder.fingerprint), chunks=rows(), replace_all=True)
    embedder.save(config.embedder_path)


def _texts(config: Config, documents: Iterable[Document], extra: Iterable[str]) -> Iterator[str]:
    for document in documents:
        yield from split_document(document.content, config)
    yield from extra


def _ingest_incremental(
    config: Config,
    backend: VectorDatabase,
    conn: Any,
    info: IndexInfo,
    changed: list[Document],
    deleted: list[str],
    result: IngestResult,
) -> None:
    """Embed only new and changed files, committing one file at a time.

    A file that fails keeps its previous content and is tried again on the next run.
    """
    if not result.changed:
        return

    embedder = create_embedder(config)
    info = replace(info, fingerprint=embedder.fingerprint)
    if changed and (dimension := embedder.dimension) != info.dimension:
        raise IndexMismatchError(
            f"The model produces {dimension}-dimension vectors, but the index stores {info.dimension}. {REBUILD_HINT}"
        )
    if deleted:
        backend.apply_changes(conn, info, delete_paths=deleted)

    for number, document in enumerate(changed, start=1):
        say(f"[{number}/{len(changed)}] {document.path}", style="dim")
        try:
            chunks = build_chunks(document, config, embedder)
        except (YaaaalragError, RuntimeError, ValueError) as e:
            warn(f"Couldn't embed {document.path}: {e}")
            result.failed += 1
            continue
        backend.apply_changes(conn, info, delete_paths=[document.path], chunks=chunks)
