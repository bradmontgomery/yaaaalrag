#!/usr/bin/env python3
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterator

from rich import print

from yaaaalrag.backends import get_backend
from yaaaalrag.chunking import chunk_text
from yaaaalrag.config import config
from yaaaalrag.embeddings import get_embedder
from yaaaalrag.extractors import ExtractionError, extract_text, get_extractor


def update_repos():
    """Pull latest changes for directories that are git repos."""
    print("[bold]Updating git repositories...[/bold]")
    for directory in config.ingestion_directories:
        path = Path(directory)
        if not path.exists():
            print(f"[red]Directory not found: {directory}[/red]")
            continue
        if not (path / ".git").exists():
            print(f"[dim]Skipping non-git directory: {directory}[/dim]")
            continue
        try:
            result = subprocess.run(["git", "pull"], cwd=path, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                print(f"[green]Updated: {directory}[/green]\n  {result.stdout.strip()}")
            else:
                print(f"[yellow]Git pull failed: {directory}[/yellow]\n  {result.stderr.strip()}")
        except Exception as e:
            print(f"[yellow]Error updating {directory}: {e}[/yellow]")


def compute_file_hash(content: str) -> str:
    """Compute SHA-256 hash of the content string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def document_generator(
    directories: list[str],
    extensions: list[str] | None = None,
) -> Iterator[tuple[Path, str, str]]:
    """Yields (file_path, content, content_hash) tuples for all supported files in directories.

    Files are discovered based on the configured extensions and extracted
    using the appropriate extractor for each file type.

    Args:
        directories: List of directory paths to search
        extensions: List of file extensions to search for (e.g., ['.md', '.txt']).
            If None, uses the configured extensions from config.

    Yields:
        Tuple of (Path object, extracted text content string, content hash string)
    """
    if extensions is None:
        extensions = config.ingestion_extensions

    for directory in directories:
        dir_path = Path(directory)
        for ext in extensions:
            # Validate that we have an extractor for this extension
            extractor = get_extractor(ext)
            if extractor is None:
                print(f"[yellow]No extractor available for '{ext}', skipping[/yellow]")
                continue

            for file_path in dir_path.rglob(f"*{ext}"):
                try:
                    # Skip hidden files
                    if file_path.name.startswith("."):
                        continue

                    content = extract_text(file_path)
                    if not content.strip():
                        print(f"[dim]Skipping empty file: {file_path}[/dim]")
                        continue
                    content_hash = compute_file_hash(content)
                    yield file_path, content, content_hash
                except ExtractionError as e:
                    print(f"[yellow]Skipping {file_path}: {e.reason}[/yellow]")
                except Exception as e:
                    print(f"[red]Error reading {file_path}: {e}[/red]")


def content_generator(
    directories: list[str],
    extensions: list[str] | None = None,
) -> Iterator[str]:
    """Yields just the content, truncated to MAX_CONTENT_LENGTH.

    Useful for fitting the embedder without loading everything into memory.
    """
    from yaaaalrag.config import MAX_CONTENT_LENGTH

    for _, content, _ in document_generator(directories, extensions):
        yield content[:MAX_CONTENT_LENGTH]


def get_existing_hashes(backend, conn) -> dict[str, str]:
    """Retrieve existing file_path: content_hash mapping from the database.

    Args:
        backend: Database backend instance
        conn: Database connection

    Returns:
        Dictionary mapping file paths to content hashes

    Note: Rows with NULL content_hash are excluded as they can't be compared
    with computed hashes.
    """
    return backend.get_existing_hashes(conn)


def main():
    from yaaaalrag.config import DEFAULT_BATCH_SIZE as BATCH_SIZE
    from yaaaalrag.config import MAX_CONTENT_LENGTH

    update_repos()

    # Get backend
    backend_type = config.backend_type
    print(f"[bold]Using {backend_type.upper()} backend[/bold]")
    backend = get_backend(backend_type, config)

    print("Connecting to database...")
    conn = backend.connect()

    try:
        # Fetch existing hashes to identify changes
        existing_hashes = get_existing_hashes(backend, conn)
        print(f"Found {len(existing_hashes)} existing documents in DB.")

        extensions = config.ingestion_extensions
        print(f"Configured extensions: {', '.join(extensions)}")
        print(f"Collecting documents from:\n{chr(10).join(config.ingestion_directories)}")

        # Get embedder and fit on all documents
        model_name = config.embedder_model
        if model_name == "ollama":
            model_identifier = config.ollama_model
        elif model_name == "sbert":
            model_identifier = config.sbert_model
        else:
            model_identifier = model_name

        # Embedder-identity guard: refuse to mix vectors from a different
        # embedder/model into an already-ingested database (the vectors
        # would share a dimension but live in incomparable spaces).
        existing_embedder_info = backend.get_embedder_info(conn)
        if existing_embedder_info is not None and (
            existing_embedder_info["embedder"] != model_name or existing_embedder_info["model"] != model_identifier
        ):
            print(
                f"[red]Embedder mismatch: this database was ingested with "
                f"'{existing_embedder_info['embedder']}' (model: {existing_embedder_info['model']}), "
                f"but config.ini specifies '{model_name}' (model: {model_identifier}).[/red]"
            )
            print(
                "[yellow]Mixing vectors from different embedders produces meaningless similarity scores. "
                "Run 'reset-db --recreate' (or --truncate to keep the current embedder) before re-ingesting "
                "with a different one.[/yellow]"
            )
            return

        print(f"Loading embedder model: {model_name}")
        embedder_class = get_embedder(model_name)

        # Instantiate embedder with model-specific parameters
        if model_name == "ollama":
            if not config.ollama_model:
                raise ValueError("ollama_model must be specified in config when using 'ollama' embedder")
            embedder = embedder_class(model=config.ollama_model, base_url=config.ollama_base_url)
        elif model_name == "sbert":
            embedder = embedder_class(model_name=config.sbert_model)
        elif model_name == "tfidf":
            embedder = embedder_class(max_features=config.tfidf_max_features)
        else:
            embedder = embedder_class()

        print(f"Fitting {model_name} embedder...")

        if model_name == "tfidf":
            # TF-IDF must see ALL documents to build the vocabulary correctly.
            # We cannot just fit on new documents.
            # Note: TfidfVectorizer accepts iterables, so we pass the generator directly
            # to avoid loading all documents into memory at once.
            print("[dim]TF-IDF requires reading all documents to fit vectorizer...[/dim]")
            embedder.fit(content_generator(config.ingestion_directories, extensions))
        else:
            # Ollama/SBERT only need one document to determine dimensions
            gen = content_generator(config.ingestion_directories, extensions)
            try:
                first_doc = next(gen)
                embedder.fit([first_doc])
            except StopIteration:
                print("[yellow]No documents found to fit embedder![/yellow]")
                return

        # Save embedder for use by MCP server
        embedder.save(config.embedder_path)
        print(f"Saved embedder to {config.embedder_path}")

        # Prepare for incremental update
        print("Analyzing changes...")

        current_files = set()
        files_to_embed = []
        failed_files = []

        # Identify new or modified files
        for file_path, content, content_hash in document_generator(config.ingestion_directories, extensions):
            str_path = str(file_path)
            current_files.add(str_path)

            # Check if file is new or modified
            if str_path not in existing_hashes or existing_hashes[str_path] != content_hash:
                files_to_embed.append((str_path, content, content_hash))
                if str_path in existing_hashes:
                    print(f"[dim]Modified: {str_path}[/dim]")
                else:
                    print(f"[dim]New: {str_path}[/dim]")

        # Identify deleted files
        files_to_delete = set(existing_hashes.keys()) - current_files

        if not files_to_embed and not files_to_delete:
            print("[green]No changes detected. Database is up to date.[/green]")
            return

        print(f"Summary: {len(files_to_embed)} to upsert, {len(files_to_delete)} to delete.")

        # Record embedder identity for the mismatch guard on future runs.
        # Only written when real work happens (not on a no-op run).
        backend.set_embedder_info(
            conn, {"embedder": model_name, "model": model_identifier, "dimension": embedder.dimension}
        )

        # Process Deletions
        if files_to_delete:
            print(f"Deleting {len(files_to_delete)} stale documents...")
            backend.delete_documents(conn, list(files_to_delete))

        # Process Upserts (Insert or Update)
        # Delete modified files first to ensure clean insertion
        modified_files = [f[0] for f in files_to_embed if f[0] in existing_hashes]
        if modified_files:
            print(f"Cleaning up {len(modified_files)} modified documents before re-insertion...")
            backend.delete_documents(conn, modified_files)

        # Embed and Insert
        if files_to_embed:
            print("Ingesting new/modified documents...")
            batch = []
            count = 0

            chunk_size = config.chunk_size
            chunk_overlap = config.chunk_overlap

            for file_path, content, content_hash in files_to_embed:
                file_ext = Path(file_path).suffix.lower()
                clean_content = content.replace("\x00", "")

                if chunk_size > 0:
                    # Chunk the full document so nothing beyond MAX_CONTENT_LENGTH
                    # (or the embedder's own token limit) goes unindexed.
                    pieces = chunk_text(clean_content, chunk_size, chunk_overlap)
                else:
                    # Legacy behavior: one row per document, truncated at MAX_CONTENT_LENGTH.
                    pieces = [clean_content[:MAX_CONTENT_LENGTH]]

                chunk_count = len(pieces)
                for chunk_index, piece in enumerate(pieces):
                    embed_text = piece[:MAX_CONTENT_LENGTH]
                    try:
                        embedding = embedder.embed(embed_text)
                    except Exception as e:
                        print(f"[red]Failed to embed {file_path} (chunk {chunk_index}): {e}[/red]")
                        failed_files.append((file_path, str(e)))
                        continue

                    metadata_dict = {"size": len(content), "file_type": file_ext}
                    if chunk_size > 0:
                        metadata_dict["chunk_index"] = chunk_index
                        metadata_dict["chunk_count"] = chunk_count
                    metadata = json.dumps(metadata_dict)
                    batch.append((file_path, piece, content_hash, embedding, metadata))

                    if len(batch) >= BATCH_SIZE:
                        backend.insert_documents(conn, batch)
                        count += len(batch)
                        print(f"Ingested {count} chunks...")
                        batch = []

            # Insert remaining documents
            if batch:
                backend.insert_documents(conn, batch)
                count += len(batch)
                print(f"Ingested {count} documents total.")

    finally:
        backend.close(conn)

    # Report any failures
    if failed_files:
        print(f"\n[yellow]Warning: {len(failed_files)} documents failed to embed:[/yellow]")
        for file_path, error in failed_files:
            print(f"  [dim]{file_path}: {error}[/dim]")

    print("Done!")


if __name__ == "__main__":
    main()
