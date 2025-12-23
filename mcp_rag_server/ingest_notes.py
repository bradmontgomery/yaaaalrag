#!/usr/bin/env python3
import os
import subprocess
import psycopg2
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import json
import configparser
import pickle
from rich import print

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), "..", "config.ini"))

DIRS = [
    d.strip()
    for d in config.get("ingestion", "directories").strip().split("\n")
    if d.strip()
]
DB_CONN = config.get("database", "connection")
VECTORIZER_PATH = os.path.join(
    os.path.dirname(__file__), "..", config.get("embedding", "vectorizer_path")
)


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
            result = subprocess.run(
                ["git", "pull"], cwd=path, capture_output=True, text=True
            )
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
    print(f"Collecting documents from:\n{'\n'.join(DIRS)}")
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

    # Fit vectorizer on all documents
    print(f"Fitting TF-IDF vectorizer on {len(documents)} documents...")
    vectorizer = TfidfVectorizer(max_features=384, stop_words="english")
    vectorizer.fit(documents)

    # Save vectorizer for use by MCP server
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    # Clear existing documents to prevent duplicates
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents")
    conn.commit()

    # Insert documents with embeddings
    print("Ingesting documents...")
    for file_path, content in file_paths:
        embedding = vectorizer.transform([content[:8000]]).toarray()[0].tolist()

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
