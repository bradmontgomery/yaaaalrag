#!/usr/bin/env python3
import os
import shutil
from pathlib import Path

from rich import print

from yaaaalrag.backends import get_backend
from yaaaalrag.config import CONFIG_DIR, CONFIG_FILE, Config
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
    cfg = Config(CONFIG_FILE)
    backend_type = cfg.backend_type
    embedder_model = cfg.embedder_model
    ollama_model = cfg.ollama_model
    ollama_base_url = cfg.ollama_base_url
    sbert_model = cfg.sbert_model
    tfidf_max_features = cfg.tfidf_max_features

    print(f"[bold]Setting up {backend_type.upper()} backend with {embedder_model} embedder[/bold]")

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
        elif embedder_model == "sbert":
            # SBERT only determines its dimension after fit(); probe with a
            # dummy document (mirrors the Ollama probing above).
            embedder = embedder_class(model_name=sbert_model)
            try:
                print("[dim]Probing SBERT model for dimension...[/dim]")
                embedder.fit(["probe"])
                embedding_dim = embedder.dimension
            except Exception as e:
                print(f"[red]Failed to load SBERT model: {e}[/red]")
                return
        elif embedder_model == "tfidf":
            embedder = embedder_class(max_features=tfidf_max_features)
            embedding_dim = embedder.dimension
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

    # Setup database using backend abstraction
    print(f"[bold]Setting up {backend_type} database...[/bold]")

    try:
        backend = get_backend(backend_type, cfg)
        backend.setup_database(embedding_dim)
        print("[bold green]Database setup complete![/bold green]")
    except Exception as e:
        print(f"[red]Error setting up database: {e}[/red]")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
