#!/usr/bin/env python3
import configparser
import json
import subprocess
from pathlib import Path

import psycopg2
from rich import print

from yaaaalrag.embeddings import get_embedder

config = configparser.ConfigParser()
config_path = Path.home() / ".yaaaalrag" / "config.ini"
config.read(config_path)

DIRS = [d.strip() for d in config.get("ingestion", "directories").strip().split("\n") if d.strip()]
DB_CONN = config.get("database", "connection")
EMBEDDER_MODEL = config.get("embedding", "model", fallback="tfidf")
EMBEDDER_PATH = Path.home() / ".yaaaalrag" / config.get("embedding", "vectorizer_path")

# Ollama-specific configuration
OLLAMA_MODEL = config.get("embedding", "ollama_model", fallback=None)
OLLAMA_BASE_URL = config.get("embedding", "ollama_base_url", fallback="http://127.0.0.1:11434")


def update_repos():
    """Pull latest changes for directories that are git repos."""
    print("[bold]Updating git repositories...[/bold]")
    for directory in DIRS:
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


def main():
    update_repos()
    print(f"Connecting to {DB_CONN}")
    conn = psycopg2.connect(DB_CONN)

    # Collect all documents first
    print(f"Collecting documents from:\n{chr(10).join(DIRS)}")
    documents = []
    file_paths = []

    for directory in DIRS:
        for md_file in Path(directory).rglob("*.md"):
            try:
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()
                documents.append(content[:8000])
                file_paths.append((md_file, content))
            except Exception as e:
                print(f"Error reading {md_file}: {e}")

    # Get embedder and fit on all documents
    print(f"Loading embedder model: {EMBEDDER_MODEL}")
    embedder_class = get_embedder(EMBEDDER_MODEL)

    # Instantiate embedder with model-specific parameters
    if EMBEDDER_MODEL == "ollama":
        if not OLLAMA_MODEL:
            raise ValueError("ollama_model must be specified in config when using 'ollama' embedder")
        embedder = embedder_class(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
    else:
        embedder = embedder_class()

    print(f"Fitting {EMBEDDER_MODEL} embedder on {len(documents)} documents...")
    embedder.fit(documents)

    # Save embedder for use by MCP server
    embedder.save(EMBEDDER_PATH)
    print(f"Saved embedder to {EMBEDDER_PATH}")

    # Clear existing documents to prevent duplicates
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents")
    conn.commit()

    # Insert documents with embeddings
    print("Ingesting documents...")
    for file_path, content in file_paths:
        embedding = embedder.embed(content[:8000])

        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (file_path, content, embedding, metadata) VALUES (%s, %s, %s, %s)",
                (
                    str(file_path),
                    content,
                    embedding,
                    json.dumps({"size": len(content)}),
                ),
            )
        conn.commit()
        print(f"Ingested {file_path}")

    conn.close()
    print("Done!")


if __name__ == "__main__":
    main()
