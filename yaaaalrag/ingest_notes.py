#!/usr/bin/env python3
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
            result = subprocess.run(["git", "pull"], cwd=path, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"[green]Updated: {directory}[/green]\n  {result.stdout.strip()}")
            else:
                print(f"[yellow]Git pull failed: {directory}[/yellow]\n  {result.stderr.strip()}")
        except Exception as e:
            print(f"[yellow]Error updating {directory}: {e}[/yellow]")


def document_generator(directories: list[str]) -> Iterator[tuple[Path, str]]:
    """Yields (file_path, content) tuples for all markdown files in directories.

    Args:
        directories: List of directory paths to search

    Yields:
        Tuple of (Path object, file content string)
    """
    for directory in directories:
        for md_file in Path(directory).rglob("*.md"):
            try:
                # Skip hidden files
                if md_file.name.startswith("."):
                    continue

                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()
                yield md_file, content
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

    for _, content in document_generator(directories):
        yield content[:MAX_CONTENT_LENGTH]


def main():
    from yaaaalrag.config import DEFAULT_BATCH_SIZE as BATCH_SIZE, MAX_CONTENT_LENGTH

    update_repos()
    print(f"Connecting to {config.db_connection}")
    conn = psycopg2.connect(config.db_connection)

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
        embedder.fit(list(content_generator(config.ingestion_directories)))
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

    # Clear existing documents to prevent duplicates
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents")
    conn.commit()

    # Insert documents with embeddings in batches
    print("Ingesting documents...")

    batch = []
    count = 0

    for file_path, content in document_generator(config.ingestion_directories):
        # Truncate content for embedding
        truncated_content = content[:MAX_CONTENT_LENGTH]

        # Generate embedding
        try:
            embedding = embedder.embed(truncated_content)
        except Exception as e:
            print(f"[red]Failed to embed {file_path}: {e}[/red]")
            continue

        batch.append((str(file_path), content, embedding, json.dumps({"size": len(content)})))

        if len(batch) >= BATCH_SIZE:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur, "INSERT INTO documents (file_path, content, embedding, metadata) VALUES %s", batch
                )
            conn.commit()
            count += len(batch)
            print(f"Ingested {count} documents...")
            batch = []

    # Insert remaining documents
    if batch:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur, "INSERT INTO documents (file_path, content, embedding, metadata) VALUES %s", batch
            )
        conn.commit()
        count += len(batch)
        print(f"Ingested {count} documents total.")

    conn.close()
    print("Done!")


if __name__ == "__main__":
    main()
