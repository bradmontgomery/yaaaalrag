# yet another attempt at a local RAG / MCP server

## Setup

1. Install pgvector: `sudo apt-get install postgresql-16-pgvector`
2. Setup database: `psql -f ~/setup_rag.sql`
3. Install Python deps: `pip install -r ~/requirements.txt`
5. Ingest notes: `python3 ~/ingest_notes.py` (one-time or periodic)
6. Restart Kiro CLI - the MCP server will auto-start

## How it works

- Your markdown files are embedded and stored in PostgreSQL with pgvector
- The MCP server provides a search_notes tool that does semantic search
- When you ask questions, I'll automatically search your notes for relevant context
- Only relevant snippets are loaded into context, not everything

## Optional improvements

- Chunk large documents before embedding
- Add incremental updates instead of full re-ingestion
- Use better embedding models (text-embedding-3-large)
- Add metadata filtering (by date, directory, etc.)