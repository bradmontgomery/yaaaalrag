# YAAAALRAG: yet another attempt at a local RAG / MCP server

[![Tests](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml/badge.svg)](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A completely offline RAG (Retrieval-Augmented Generation) system that provides semantic search over your markdown
notes through the Model Context Protocol (MCP).

## Prerequisites

- PostgreSQL 16+ with pgvector extension
- Python 3.13+
- uv (Python package manager)

Install pgvector:

```bash
sudo apt-get install postgresql-16-pgvector
```

## Setup

1. **Clone and install dependencies:**
   ```bash
   git clone <repo-url>
   cd yaaaalrag
   uv sync
   ```

2. **Setup database and configuration:**
   ```bash
   uv run setup-db
   ```

   This will:
   - Create `~/.yaaaalrag/` directory
   - Copy `config.ini.example` to `~/.yaaaalrag/config.ini`
   - Create the PostgreSQL database and tables

3. **Configure the application:**
   ```bash
   # Edit ~/.yaaaalrag/config.ini with your settings
   ```

   Key settings to update:
   - `database.connection`: Your PostgreSQL connection string
   - `ingestion.directories`: Paths to your markdown notes/wikis

4. **Ingest your notes:**
   ```bash
   uv run ingest-notes
   ```
   Run this periodically to update the index with new/changed notes.

5. **Run the MCP server:**
   ```bash
   uv run mcp-server
   ```

## Usage

Once running, the MCP server provides a `search_notes` tool that performs semantic search across your ingested
markdown files. Configure your MCP client to connect to this server.

Example MCP client configuration (for Claude Desktop):
```json
{
  "mcpServers": {
    "notes-rag": {
      "command": "uv",
      "args": ["run", "mcp-server"],
      "cwd": "/path/to/yaaaalrag"
    }
  }
}
```

## How it works

- Markdown files are embedded using TF-IDF and stored in PostgreSQL with pgvector
- The MCP server provides a `search_notes` tool for semantic search
- Only relevant snippets are loaded into context, not entire files
- Everything runs completely offline - no external API calls

### Notes on embedding

Uses TF-IDF (Term Frequency-Inverse Document Frequency) for embeddings via `scikit-learn`. This is
keyword-based rather than semantic (unlike transformer models), but it's fast, reliable, and works entirely
offline without downloading models.

Creates 384-dimensional vectors and saves the fitted vectorizer to `vectorizer.pkl` for consistent embeddings
between ingestion and search.

## Project Structure

- `yaaaalrag/setup_db.py` - Database initialization
- `yaaaalrag/ingest_notes.py` - Note ingestion and embedding
- `yaaaalrag/server.py` - MCP server implementation
- `config.ini.example` - Configuration template
- `~/.yaaaalrag/config.ini` - User configuration (created by setup-db)
- `~/.yaaaalrag/vectorizer.pkl` - TF-IDF vectorizer (created by ingest-notes)

## Troubleshooting

**Database connection errors:**
- Verify PostgreSQL is running: `sudo systemctl status postgresql`
- Check your username in `config.ini` matches your PostgreSQL user
- Ensure `notes_rag` database exists: `psql -l`

**Missing vectorizer.pkl:**
- Run `uv run ingest-notes` to generate the vectorizer

**No search results:**
- Verify notes were ingested: `psql notes_rag -c "SELECT COUNT(*) FROM documents;"`
- Check that paths in `config.ini` are correct and contain .md files

## Potential future improvements

- Chunk large documents before embedding
- Add incremental updates instead of full re-ingestion
- Use transformer-based embedding models (e.g., sentence-transformers)
- Add metadata filtering (by date, directory, tags)
