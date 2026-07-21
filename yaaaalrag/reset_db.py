#!/usr/bin/env python3
"""Truncate or recreate the documents store — the fix for the stale-vector trap.

Switching embedders, changing tfidf_max_features, or enabling chunking on an
existing SQLite database all require a clean slate: content-hash-based
incremental ingestion has no way to detect that the *meaning* of the vectors
changed, only that the *content* did. Use `--recreate` for schema changes
(embedder dimension change, adopting chunking on SQLite); use `--truncate`
(the default) to just wipe and re-ingest with the same schema.
"""

import argparse
import sys

from rich import print

from yaaaalrag.backends import get_backend
from yaaaalrag.config import config
from yaaaalrag.embeddings import get_embedder


def _determine_embedding_dim() -> int:
    """Determine the embedding dimension for the currently configured embedder."""
    model_name = config.embedder_model
    embedder_class = get_embedder(model_name)

    if model_name == "ollama":
        if not config.ollama_model:
            raise ValueError("ollama_model must be specified in config when using 'ollama' embedder")
        embedder = embedder_class(model=config.ollama_model, base_url=config.ollama_base_url)
        embedder.fit(["probe"])
    elif model_name == "sbert":
        embedder = embedder_class(model_name=config.sbert_model)
        embedder.fit(["probe"])
    elif model_name == "tfidf":
        embedder = embedder_class(max_features=config.tfidf_max_features)
    else:
        embedder = embedder_class()

    return embedder.dimension


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reset-db",
        description="Truncate or recreate the yaaaalrag documents store.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--truncate",
        action="store_true",
        help="Delete all rows, keep schema/indexes (default). Use when re-ingesting with the same embedder.",
    )
    mode.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate tables/indexes. Required when the embedder dimension changes "
        "or a schema change (e.g. enabling chunking) needs to take effect.",
    )
    parser.add_argument(
        "--keep-vectorizer",
        action="store_true",
        help="Don't delete the local embedder artifact (vectorizer.pkl / sbert config). "
        "Default is to delete it, since a stale artifact is exactly the silent-vector-mixing trap.",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="Skip the interactive confirmation prompt.")
    args = parser.parse_args(argv)

    recreate = args.recreate
    action = "recreate (drop + rebuild schema)" if recreate else "truncate (delete all rows)"

    backend_type = config.backend_type
    print(f"[bold]About to {action} the {backend_type.upper()} documents store.[/bold]")
    print("[yellow]This is irreversible — all ingested documents will be removed.[/yellow]")
    if not args.keep_vectorizer:
        print(f"[yellow]The local embedder artifact ({config.embedder_path}) will also be deleted.[/yellow]")

    if not args.yes:
        answer = input("Type 'yes' to continue: ").strip().lower()
        if answer != "yes":
            print("[dim]Aborted.[/dim]")
            return 1

    backend = get_backend(backend_type, config)
    conn = backend.connect()
    try:
        if recreate:
            backend.drop_all(conn)
        else:
            backend.truncate_documents(conn)
    finally:
        backend.close(conn)

    if recreate:
        # setup_database manages its own connection(s) (and, for PostgreSQL,
        # creates the target database itself if needed).
        embedding_dim = _determine_embedding_dim()
        backend.setup_database(embedding_dim)
        print(f"[green]Schema recreated (embedding dimension: {embedding_dim}).[/green]")
    else:
        print("[green]Documents store truncated.[/green]")

    if not args.keep_vectorizer and config.embedder_path.exists():
        config.embedder_path.unlink()
        print(f"[green]Deleted {config.embedder_path}[/green]")

    print("[bold green]Done. Run 'ingest-notes' to re-populate the store.[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
