#!/usr/bin/env python3
import os
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from pathlib import Path
from rich import print
import shutil

def main():
    # Create ~/.yaaaalrag directory
    config_dir = Path.home() / ".yaaaalrag"
    config_dir.mkdir(exist_ok=True)
    print(f"[green]Created config directory: {config_dir}[/green]")
    
    # Copy config.ini.example if config.ini doesn't exist
    config_file = config_dir / "config.ini"
    if not config_file.exists():
        example_file = Path(__file__).parent.parent / "config.ini.example"
        if example_file.exists():
            shutil.copy(example_file, config_file)
            print(f"[yellow]Created {config_file} from template[/yellow]")
            print(f"[yellow]Please edit {config_file} with your settings[/yellow]")
        else:
            print(f"[red]Warning: config.ini.example not found[/red]")
    
    print("[bold]Setting up notes_rag database...[/bold]")
    
    # Connect to default postgres database to create new database
    try:
        conn = psycopg2.connect(dbname='postgres')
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
        conn = psycopg2.connect(dbname='notes_rag')
        cur = conn.cursor()
        
        # Create vector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        print("[green]Created vector extension[/green]")
        
        # Create documents table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                file_path TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector(384),
                metadata JSONB,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        print("[green]Created documents table[/green]")
        
        # Create index
        cur.execute("""
            CREATE INDEX IF NOT EXISTS documents_embedding_idx 
            ON documents USING ivfflat (embedding vector_cosine_ops) 
            WITH (lists = 100)
        """)
        print("[green]Created vector index[/green]")
        
        conn.commit()
        cur.close()
        conn.close()
        
        print("[bold green]Database setup complete![/bold green]")
    except Exception as e:
        print(f"[red]Error setting up database: {e}[/red]")

if __name__ == "__main__":
    main()
