#!/usr/bin/env python3
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterator

import psycopg2
import psycopg2.extras
from rich import print

from yaaaalrag.config import config
from yaaaalrag.embeddings import get_embedder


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


def document_generator(directories: list[str]) -> Iterator[tuple[Path, str, str]]:
    """Yields (file_path, content, content_hash) tuples for all markdown files in directories.

    Args:
        directories: List of directory paths to search

    Yields:
        Tuple of (Path object, file content string, content hash string)
    """
    for directory in directories:
        for md_file in Path(directory).rglob("*.md"):
            try:
                # Skip hidden files
                if md_file.name.startswith("."):
                    continue

                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()

                content_hash = compute_file_hash(content)
                yield md_file, content, content_hash
            except UnicodeDecodeError:
                print(f"[yellow]Skipping {md_file}: Encoding error[/yellow]")
            except PermissionError:
                print(f"[red]Skipping {md_file}: Permission denied[/red]")
            except Exception as e:
                print(f"[red]Error reading {md_file}: {e}[/red]")


def content_generator(directories: list[str]) -> Iterator[str]:
    """Yields just the content, truncated to MAX_CONTENT_LENGTH.

    Useful for fitting the embedder without loading everything into memory.
    """
    from yaaaalrag.config import MAX_CONTENT_LENGTH

    for _, content, _ in document_generator(directories):
        yield content[:MAX_CONTENT_LENGTH]


def get_existing_hashes(conn) -> dict[str, str]:
    """Retrieve existing file_path: content_hash mapping from the database.

    Note: Rows with NULL content_hash are excluded as they can't be compared
    with computed hashes.
    """
    with conn.cursor() as cur:
        # We need to handle the case where content_hash column might not exist yet or is NULL
        # But setup_db.py should have added it.
        try:
            cur.execute("SELECT file_path, content_hash FROM documents WHERE content_hash IS NOT NULL")
            results = cur.fetchall()
            return {row[0]: row[1] for row in results}
        except Exception as e:
            print(f"[yellow]Could not fetch existing hashes (first run?): {e}[/yellow]")
            conn.rollback()
            return {}


def main():
    from yaaaalrag.config import DEFAULT_BATCH_SIZE as BATCH_SIZE
    from yaaaalrag.config import MAX_CONTENT_LENGTH

    update_repos()
    print(f"Connecting to {config.db_connection}")
    conn = psycopg2.connect(config.db_connection)

    # Fetch existing hashes to identify changes
    existing_hashes = get_existing_hashes(conn)
    print(f"Found {len(existing_hashes)} existing documents in DB.")

    print(f"Collecting documents from:\n{chr(10).join(config.ingestion_directories)}")

    # Get embedder and fit on all documents
    model_name = config.embedder_model
    print(f"Loading embedder model: {model_name}")
    embedder_class = get_embedder(model_name)

    # Instantiate embedder with model-specific parameters
    if model_name == "ollama":
        if not config.ollama_model:
            raise ValueError("ollama_model must be specified in config when using 'ollama' embedder")
        embedder = embedder_class(model=config.ollama_model, base_url=config.ollama_base_url)
    else:
        embedder = embedder_class()

    print(f"Fitting {model_name} embedder...")

    if model_name == "tfidf":
        # TF-IDF must see ALL documents to build the vocabulary correctly.
        # We cannot just fit on new documents.
        # Note: TfidfVectorizer accepts iterables, so we pass the generator directly
        # to avoid loading all documents into memory at once.
        print("[dim]TF-IDF requires reading all documents to fit vectorizer...[/dim]")
        embedder.fit(content_generator(config.ingestion_directories))
    else:
        # Ollama only needs one document to determine dimensions
        gen = content_generator(config.ingestion_directories)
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
    for file_path, content, content_hash in document_generator(config.ingestion_directories):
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
        conn.close()
        return

    print(f"Summary: {len(files_to_embed)} to upsert, {len(files_to_delete)} to delete.")

    # Process Deletions
    if files_to_delete:
        print(f"Deleting {len(files_to_delete)} stale documents...")
        with conn.cursor() as cur:
            # Delete in batches to be safe, though DELETE WHERE IN (...) is usually fine for moderate sizes
            files_list = list(files_to_delete)
            # Create a tuple string for SQL IN clause
            cur.execute("DELETE FROM documents WHERE file_path = ANY(%s)", (files_list,))
        conn.commit()

    # Process Upserts (Insert or Update)
    # Since we can't easily do ON CONFLICT UPDATE with pgvector embedding easily without some boilerplate,
    # and we already know which files are modified, we can just DELETE them if they exist and INSERT new.
    # Or rely on the fact that we might have just deleted them? No, we didn't delete modified ones above.

    # Let's delete modified files first to ensure clean insertion
    modified_files = [f[0] for f in files_to_embed if f[0] in existing_hashes]
    if modified_files:
        print(f"Cleaning up {len(modified_files)} modified documents before re-insertion...")
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE file_path = ANY(%s)", (modified_files,))
        conn.commit()

    # Embed and Insert
    if files_to_embed:
        print("Ingesting new/modified documents...")
        batch = []
        count = 0

        for file_path, content, content_hash in files_to_embed:
            # Truncate content for embedding
            truncated_content = content[:MAX_CONTENT_LENGTH]

            # Generate embedding
            try:
                embedding = embedder.embed(truncated_content)
            except Exception as e:
                print(f"[red]Failed to embed {file_path}: {e}[/red]")
                failed_files.append((file_path, str(e)))
                continue

            batch.append((file_path, content, content_hash, embedding, json.dumps({"size": len(content)})))

            if len(batch) >= BATCH_SIZE:
                with conn.cursor() as cur:
                    psycopg2.extras.execute_values(
                        cur,
                        "INSERT INTO documents (file_path, content, content_hash, embedding, metadata) VALUES %s",
                        batch,
                    )
                conn.commit()
                count += len(batch)
                print(f"Ingested {count} documents...")
                batch = []

        # Insert remaining documents
        if batch:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    "INSERT INTO documents (file_path, content, content_hash, embedding, metadata) VALUES %s",
                    batch,
                )
            conn.commit()
            count += len(batch)
            print(f"Ingested {count} documents total.")

    conn.close()

    # Report any failures
    if failed_files:
        print(f"\n[yellow]Warning: {len(failed_files)} documents failed to embed:[/yellow]")
        for file_path, error in failed_files:
            print(f"  [dim]{file_path}: {error}[/dim]")

    print("Done!")


if __name__ == "__main__":
    main()
