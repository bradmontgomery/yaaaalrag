# YAAAALRAG: yet another attempt at a local RAG / MCP server

[![Tests](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml/badge.svg)](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A completely offline RAG (Retrieval-Augmented Generation) system that provides semantic search over your
documents through the Model Context Protocol (MCP).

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
   - `ingestion.directories`: Paths to your document directories
   - `ingestion.extensions`: File extensions to index (default: `.md, .txt`)

   **Supported File Formats:**

   Markdown (`.md`) and plain text (`.txt`) are supported out of the box.
   Additional formats require optional dependencies:

   ```bash
   # Individual format groups
   pip install yaaaalrag[html]         # .html, .htm
   pip install yaaaalrag[pdf]          # .pdf
   pip install yaaaalrag[docx]         # .docx
   pip install yaaaalrag[xlsx]         # .xlsx
   pip install yaaaalrag[pptx]         # .pptx
   pip install yaaaalrag[odf]          # .odt, .ods, .odp

   # Or install all format support at once
   pip install yaaaalrag[all-formats]
   ```

   Then add the extensions to your config:
   ```ini
   [ingestion]
   extensions = .md, .txt, .pdf, .docx, .html
   ```

   **Optional Embedding Configuration:**

   *Sentence-Transformers (recommended for semantic search):*
   ```ini
   [embedding]
   model = sbert
   sbert_model = all-MiniLM-L6-v2
   ```
   Install with: `pip install yaaaalrag[sbert]`

   The model is downloaded on first run and cached locally. Subsequent runs are fully offline.

   *Ollama:*
   To use Ollama for embeddings, update these settings in the `[embedding]` section:
   - `model = ollama`
   - `ollama_model = nomic-embed-text` (or any other embedding model)
   - `ollama_base_url = http://127.0.0.1:11434`
   - `ollama_timeout = 30` (timeout in seconds)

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
documents. Configure your MCP client to connect to this server.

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

## Claude Code Plugin

yaaaalrag is available as a Claude Code plugin. The plugin automatically starts
the MCP server and includes a skill that teaches Claude when and how to search
your knowledge base.

**What it provides:** automatic `search_notes` tool availability + an
intelligent search skill that activates when your questions could benefit from
local documents.

**What you still need:** PostgreSQL + pgvector, Python 3.13+ with uv, and the
initial setup steps above (setup-db, config, ingest-notes).

Install from the marketplace:

```
/plugin marketplace add bradmontgomery/yaaaalrag
```

See [docs/plugin.md](docs/plugin.md) for full details, local testing
instructions, and troubleshooting.

## How it works

- Documents are extracted to plain text, embedded using TF-IDF, and stored in PostgreSQL with pgvector
- Supports multiple file formats: Markdown, plain text, HTML, PDF, MS Office, and OpenDocument
- The MCP server provides a `search_notes` tool for semantic search
- Only relevant snippets are loaded into context, not entire files
- Everything runs completely offline - no external API calls

### Notes on embedding

Uses TF-IDF (Term Frequency-Inverse Document Frequency) for embeddings via `scikit-learn` by default. This is keyword-based rather than semantic, but it's fast, reliable, and works entirely offline.

For true semantic search, you can configure **sentence-transformers** (`model = sbert`) which provides high-quality embeddings that run fully offline (after initial model download). Alternatively, use **Ollama** for semantic embeddings using local LLMs.

### Incremental Ingestion

The ingestion process uses content hashing (SHA-256) to track changes. Subsequent runs of `ingest-notes` will only process:
- New files
- Modified files
- Deleted files

Unchanged files are skipped, making re-ingestion significantly faster.

## Project Structure

- `yaaaalrag/setup_db.py` - Database initialization
- `yaaaalrag/ingest_notes.py` - Document ingestion and embedding
- `yaaaalrag/server.py` - MCP server implementation
- `yaaaalrag/extractors/` - Pluggable text extraction for multiple file formats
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
- Check that paths in `config.ini` are correct and contain supported files

## Potential future improvements

- Chunk large documents before embedding
- Add incremental updates instead of full re-ingestion
- Add metadata filtering (by date, directory, tags)
