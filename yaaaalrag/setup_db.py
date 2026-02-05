#!/usr/bin/env python3
import configparser
import os
import shutil
from pathlib import Path

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from rich import print

from yaaaalrag.config import CONFIG_DIR, CONFIG_FILE
from yaaaalrag.embeddings import get_embedder


def main():
    # Create ~/.yaaaalrag directory with secure permissions
    if not CONFIG_DIR.exists():
        CONFIG_DIR.mkdir(mode=0o700, exist_ok=True)
        print(f"[green]Created config directory: {CONFIG_DIR} with mode 700[/green]")
    else:
        # Ensure permissions are secure
        current_mode = os.stat(CONFIG_DIR).st_mode & 0o777
        if current_mode != 0o700:
            os.chmod(CONFIG_DIR, 0o700)
            print("[yellow]Updated config directory permissions to 700[/yellow]")

    # Copy config.ini.example if config.ini doesn't exist
    if not CONFIG_FILE.exists():
        example_file = Path(__file__).parent.parent / "config.ini.example"
        if example_file.exists():
            shutil.copy(example_file, CONFIG_FILE)
            # Ensure config file is only readable by user
            os.chmod(CONFIG_FILE, 0o600)
            print(f"[yellow]Created {CONFIG_FILE} from template[/yellow]")
            print(f"[yellow]Please edit {CONFIG_FILE} with your settings[/yellow]")
        else:
            print("[red]Warning: config.ini.example not found[/red]")

    # Read configuration to determine embedding dimension
    config = configparser.ConfigParser()
    config.read(CONFIG_FILE)

    embedder_model = config.get("embedding", "model", fallback="tfidf")
    ollama_model = config.get("embedding", "ollama_model", fallback="")
    ollama_base_url = config.get("embedding", "ollama_base_url", fallback="http://127.0.0.1:11434")

    print(f"[bold]Setting up database for embedder: {embedder_model}[/bold]")

    # Get embedder dimension
    try:
        embedder_class = get_embedder(embedder_model)

        # Handle Ollama embedder special case
        if embedder_model == "ollama":
            if not ollama_model:
                print("[red]Error: ollama_model not specified in config[/red]")
                return
            embedder = embedder_class(model=ollama_model, base_url=ollama_base_url)
            # For Ollama, we can't determine dimension without fitting/embedding
            # But we can try to fit on a dummy document
            try:
                print("[dim]Probing Ollama model for dimension...[/dim]")
                embedder.fit(["probe"])
                embedding_dim = embedder.dimension
            except Exception as e:
                print(f"[red]Failed to probe Ollama model: {e}[/red]")
                print("[yellow]Please ensure Ollama is running and the model is pulled.[/yellow]")
                return
        else:
            embedder = embedder_class()
            embedding_dim = embedder.dimension

        print(f"[green]Embedding dimension: {embedding_dim}[/green]")

        # Validate embedding_dim to prevent SQL injection
        if not isinstance(embedding_dim, int) or embedding_dim <= 0 or embedding_dim > 10000:
            print(f"[red]Error: Invalid embedding dimension: {embedding_dim}[/red]")
            return
    except ValueError as e:
        print(f"[red]Error: {e}[/red]")
        return

    print("[bold]Setting up notes_rag database...[/bold]")

    # Connect to default postgres database to create new database
    try:
        conn = psycopg2.connect(dbname="postgres")
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cur = conn.cursor()

        # Check if database exists
        cur.execute("SELECT 1 FROM pg_database WHERE datname='notes_rag'")
        exists = cur.fetchone()

        if exists:
            print("[yellow]Database 'notes_rag' already exists[/yellow]")
        else:
            cur.execute("CREATE DATABASE notes_rag")
            print("[green]Created database 'notes_rag'[/green]")

        cur.close()
        conn.close()
    except Exception as e:
        print(f"[red]Error creating database: {e}[/red]")
        return

    # Connect to notes_rag database to create extension and table
    try:
        conn = psycopg2.connect(dbname="notes_rag")
        cur = conn.cursor()

        # Create vector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        print("[green]Created vector extension[/green]")

        # Create documents table with dynamic vector dimension
        # Note: If table exists with different dimension, this won't alter it.
        # Users must drop the table manually if changing dimensions.
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                file_path TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT,
                embedding vector({embedding_dim}),
                metadata JSONB,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """
        )
        print("[green]Created documents table[/green]")

        # Ensure content_hash column exists (for existing tables)
        cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT")

        # Create index
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS documents_embedding_idx
            ON documents USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100)
        """
        )
        print("[green]Created vector index[/green]")

        conn.commit()
        cur.close()
        conn.close()

        print("[bold green]Database setup complete![/bold green]")
    except Exception as e:
        print(f"[red]Error setting up database: {e}[/red]")


if __name__ == "__main__":
    main()
