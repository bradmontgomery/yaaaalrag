# 💾 YAAAALRAG

## yet another attempt at a local RAG / MCP server

[![Tests](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml/badge.svg)](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A completely offline RAG (Retrieval-Augmented Generation) system that provides semantic search over your
documents through the Model Context Protocol (MCP).

## Prerequisites

- Python 3.13+
- uv (Python package manager)
- **Optional:** PostgreSQL 16+ with pgvector extension (if using PostgreSQL backend)

By default, YAAAALRAG uses SQLite with no external dependencies required.

## Setup

1. **Clone and install dependencies:**
   ```bash
   git clone <repo-url>
   cd yaaaalrag
   uv sync
   ```

   > **Developers:** run `make install` instead — it installs dev dependencies (pytest, ruff, etc.) needed to run the test suite.

2. **Setup database and configuration:**
   ```bash
   uv run setup-db
   ```

   This will:
   - Create `~/.yaaaalrag/` directory
   - Copy `config.ini.example` to `~/.yaaaalrag/config.ini`
   - Create the SQLite database (default) or PostgreSQL database

3. **Configure the application:**
   ```bash
   # Edit ~/.yaaaalrag/config.ini with your settings
   ```

   The default configuration uses SQLite with no additional setup needed.

   Key settings to update:
   - `ingestion.directories`: Paths to your document directories
   - `ingestion.extensions`: File extensions to index (default: `.md, .txt`)

   **Using PostgreSQL (optional):**

   If you prefer PostgreSQL:

   1. Install PostgreSQL 16+ and pgvector extension:
      ```bash
      sudo apt-get install postgresql-16-pgvector
      ```

   2. Install PostgreSQL Python driver:
      ```bash
      uv pip install yaaaalrag[postgresql]
      ```

   3. Update your config (`~/.yaaaalrag/config.ini`):
      ```ini
      [database]
      backend = postgresql
      connection = dbname=notes_rag user=YOUR_USERNAME
      ```

   **Supported File Formats:**

   Markdown (`.md`) and plain text (`.txt`) are supported out of the box.
   Additional formats require optional dependencies:

   ```bash
   # Individual format groups
   uv pip install yaaaalrag[html]         # .html, .htm
   uv pip install yaaaalrag[pdf]          # .pdf
   uv pip install yaaaalrag[docx]         # .docx
   uv pip install yaaaalrag[xlsx]         # .xlsx
   uv pip install yaaaalrag[pptx]         # .pptx
   uv pip install yaaaalrag[odf]          # .odt, .ods, .odp

   # Or install all format support at once
   uv pip install yaaaalrag[all-formats]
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
   Install with: `uv pip install yaaaalrag[sbert]`

   The model is downloaded on first run and cached locally. Subsequent runs are fully offline.

   *Ollama:*
   To use Ollama for embeddings, update these settings in the `[embedding]` section:
   - `model = ollama`
   - `ollama_model = nomic-embed-text` (or any other embedding model)
   - `ollama_base_url = http://127.0.0.1:11434`
   - `ollama_timeout = 30` (timeout in seconds)

   *TF-IDF vocabulary size:*
   TF-IDF stays fully supported alongside sbert/Ollama — it's not going away, just not the
   best default for larger corpora. Its vocabulary size (and vector dimension) is configurable:
   ```ini
   [embedding]
   model = tfidf
   tfidf_max_features = 384  # raise for larger corpora; see "Notes on embedding" below
   ```

4. **Ingest your notes:**
   ```bash
   uv run ingest-notes
   ```
   Run this periodically to update the index with new/changed notes. If any configured directories are git repositories, `ingest-notes` will automatically run `git pull` on them before ingesting.

5. **Run the MCP server:**
   ```bash
   uv run mcp-server
   ```

## Usage

There are two ways to search your ingested documents. Both run identical
retrieval logic — same embedder, same hybrid search, same ranking — so they
return the same results.

### MCP server (primary)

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

### `query-notes` CLI (fallback)

For when MCP isn't an option — a quick search from a terminal, a shell script,
or a coding agent that only has shell access:

```bash
uv run query-notes "search terms"
uv run query-notes "search terms" --limit 10
uv run query-notes "search terms" --config /path/to/config.ini
```

Options:

- `--limit N` — number of results (default: 5)
- `--config PATH` — alternate config file (default: `~/.yaaaalrag/config.ini`)

Each result prints the source file path, a score, and the first 500 characters
of the matching chunk. The score line is labeled `Score` under hybrid search
(the default) and `Similarity` under dense-only search — see
[Hybrid (BM25 + dense) search](#hybrid-bm25--dense-search) for why the two
aren't on the same scale.

If you're on the PostgreSQL backend, the CLI needs the driver in the
environment it runs in:

```bash
uv run --extra postgresql query-notes "search terms"
```

## Claude Code Plugin

yaaaalrag is available as a Claude Code plugin. The plugin automatically starts
the MCP server and includes a skill that teaches Claude when and how to search
your knowledge base.

**What it provides:** automatic `search_notes` tool availability + an
intelligent search skill that activates when your questions could benefit from
local documents.

**What you still need:** Python 3.13+ with uv, and the
initial setup steps above (setup-db, config, ingest-notes). PostgreSQL is optional
(SQLite is used by default).

Install from the marketplace:

```
/plugin marketplace add bradmontgomery/yaaaalrag
```

See [docs/plugin.md](docs/plugin.md) for full details, local testing
instructions, and troubleshooting.

## Choosing a Backend

YAAAALRAG supports two vector database backends:

### SQLite (Default)
- **Pros:** Zero setup, single file database, portable, fully offline
- **Cons:** Single writer at a time (fine for personal use)
- **Best for:** Personal knowledge bases, testing, simple deployments
- **Storage:** Supports vector quantization for reduced disk usage

### PostgreSQL
- **Pros:** Multi-user support, advanced features, production-ready
- **Cons:** Requires PostgreSQL server installation and pgvector extension
- **Best for:** Multi-user environments, production deployments, existing PostgreSQL infrastructure

### Vector Quantization (SQLite only)

Reduce storage by quantizing vectors in SQLite:

```ini
[database]
vector_quantization = int8  # or 'binary'
```

- `none` (default): Full precision float32 (~4 bytes per dimension)
- `int8`: Values quantized to 1/127 precision steps, stored as float32 (~4 bytes per dimension, minimal quality loss)
- `binary`: Values thresholded to 0.0/1.0, stored as float32 (~4 bytes per dimension, significant quality loss)

> **Note:** sqlite-vec 0.1.x stores all quantization modes as float32 in a `float[N]` column. Storage savings require a future sqlite-vec release with working `int8[N]`/`bit[N]` vec0 support.

**Note:** Change quantization before first ingestion, or re-ingest all documents after changing.

## How it works

- Documents are extracted to plain text, chunked, and embedded using TF-IDF (default), sentence-transformers, or Ollama
- Stored in SQLite with sqlite-vec (default) or PostgreSQL with pgvector
- Supports multiple file formats: Markdown, plain text, HTML, PDF, MS Office, and OpenDocument
- Searchable through the MCP server's `search_notes` tool or the `query-notes` CLI, both combining dense (vector) and lexical (BM25-style) search
- Only relevant chunks are loaded into context, not entire files
- Everything runs completely offline - no external API calls

### Notes on embedding

Uses TF-IDF (Term Frequency-Inverse Document Frequency) for embeddings via `scikit-learn` by default. This is keyword-based rather than semantic, but it's fast, reliable, and works entirely offline. TF-IDF's vocabulary size defaults to 384 features, which keeps vectors small but can cause collisions on larger corpora — raise `tfidf_max_features` in `config.ini` if searches feel imprecise on a few thousand+ documents (changing it requires `reset-db --recreate`, since it changes the vector width).

For true semantic search, you can configure **sentence-transformers** (`model = sbert`) which provides high-quality embeddings that run fully offline (after initial model download). The recommended default model is `all-MiniLM-L6-v2` — it's fast and symmetric (no separate query-embedding prefix needed). Alternatively, use **Ollama** for semantic embeddings using local LLMs.

TF-IDF and sbert are not interchangeable mid-database: see "Switching embedders" below.

### Chunking

Long documents are split into smaller chunks before embedding, so a match anywhere in a document is retrievable. Without chunking, embedders silently truncate long input — `all-MiniLM-L6-v2`, for example, only sees the first ~256 tokens (~1000 characters) of whatever it's given.

Chunk size and overlap are configurable in `config.ini` (`[ingestion] chunk_size` / `chunk_overlap`), measured in **characters, not tokens** (there's no tokenizer dependency):

```ini
[ingestion]
chunk_size = 1000    # 0 disables chunking (legacy: one row per document)
chunk_overlap = 100
```

Chunking splits on markdown headings first, then paragraph boundaries, packing content up to `chunk_size` characters with `chunk_overlap` characters of trailing context carried into the next chunk. Each chunk is stored and embedded as its own row, sharing the source file's path and content hash.

Enabling chunking on an existing SQLite database requires `reset-db --recreate` first (see below) — the schema needs to allow multiple rows per file.

### Vector index tuning (PostgreSQL)

At the scale of most personal/small-team note collections (up to ~100K chunks), an exact sequential scan over the vectors is fast and has perfect recall — no ANN index needed. This is the default (`vector_index = none`).

If your corpus grows large enough that scans become slow, opt into an IVFFlat index:
```ini
[database]
vector_index = ivfflat
```
The index's `lists` parameter is computed automatically from the current row count (`lists ≈ rows / 1000`) at `setup-db`/`reset-db --recreate` time — run one of those again after a large ingestion to keep it well-tuned.

### Hybrid (BM25 + dense) search

By default, `search_notes` combines vector similarity search with lexical full-text search (PostgreSQL's `tsvector`/GIN, or SQLite's FTS5 when available), merging the two ranked lists with Reciprocal Rank Fusion. This helps a lot with exact-term queries — ticker symbols, codenames, acronyms — that pure dense embeddings can miss.

Disable it to fall back to dense-only search:
```ini
[retrieval]
hybrid_search = false
```

On SQLite, hybrid search silently degrades to dense-only if the local `sqlite3` build lacks FTS5 support.

### Switching embedders / resetting the database

Ingestion tracks changes by content hash, which doesn't change when you switch embedders (e.g. `tfidf` → `sbert`) or raise `tfidf_max_features`. Without a reset, `ingest-notes` refuses to proceed if it detects the database already holds vectors from a different embedder — mixing vector spaces would make similarity scores meaningless. Use `reset-db`:

```bash
uv run reset-db --truncate     # same embedder/schema, clean re-ingest (default)
uv run reset-db --recreate     # embedder/dimension change, or a schema change (e.g. enabling chunking)
uv run reset-db --recreate -y  # skip the confirmation prompt
```

Both modes also delete the local embedder artifact (`~/.yaaaalrag/vectorizer.pkl` or the sbert config) by default; pass `--keep-vectorizer` to preserve it. After resetting, run `ingest-notes` again to repopulate the store.

### Incremental Ingestion

The ingestion process uses content hashing (SHA-256) to track changes. Subsequent runs of `ingest-notes` will only process:
- New files
- Modified files
- Deleted files

Unchanged files are skipped, making re-ingestion significantly faster.

## Project Structure

- `yaaaalrag/backends/` - Database backend abstraction (SQLite, PostgreSQL)
- `yaaaalrag/embeddings/` - Pluggable embedders (TF-IDF, sentence-transformers, Ollama)
- `yaaaalrag/chunking.py` - Document chunking for ingestion
- `yaaaalrag/config.py` - Configuration loading and defaults
- `yaaaalrag/retrieval.py` - Reciprocal Rank Fusion for hybrid search
- `yaaaalrag/setup_db.py` - Database initialization
- `yaaaalrag/ingest_notes.py` - Document ingestion and embedding
- `yaaaalrag/reset_db.py` - Truncate/recreate the documents store
- `yaaaalrag/server.py` - MCP server implementation
- `yaaaalrag/query_notes.py` - Standalone CLI for searching without MCP
- `yaaaalrag/extractors/` - Pluggable text extraction for multiple file formats
- `config.ini.example` - Configuration template
- `~/.yaaaalrag/config.ini` - User configuration (created by setup-db)
- `~/.yaaaalrag/vectorizer.pkl` - TF-IDF vectorizer (created by ingest-notes)
- `~/.yaaaalrag/notes.db` - SQLite database (if using SQLite backend)

## Troubleshooting

**SQLite database locked:**
- Ensure no other process is accessing `~/.yaaaalrag/notes.db`
- SQLite allows multiple readers but only one writer at a time

**"PostgreSQL backend requires psycopg2 to be installed":**
- The PostgreSQL driver isn't present in the environment you're running from. Install it with `uv pip install yaaaalrag[postgresql]`, or run the command with the extra: `uv run --extra postgresql query-notes "..."`
- The SQLite backend (the default) needs no extra driver

**Database connection errors (PostgreSQL):**
- Verify PostgreSQL is running: `sudo systemctl status postgresql`
- Check your username in `config.ini` matches your PostgreSQL user
- Ensure `notes_rag` database exists: `psql -l`

**Missing vectorizer.pkl:**
- Run `uv run ingest-notes` to generate the vectorizer

**No search results:**
- Verify notes were ingested: Check for files in configured directories
- SQLite: `sqlite3 ~/.yaaaalrag/notes.db "SELECT COUNT(*) FROM documents;"`
- PostgreSQL: `psql notes_rag -c "SELECT COUNT(*) FROM documents;"`
- Check that paths in `config.ini` are correct and contain supported files

**"Embedder mismatch" error from `ingest-notes` or `search_notes`:**
- The database holds vectors from a different embedder/model than the one currently configured. Run `uv run reset-db --recreate` (or `--truncate` if you're reverting to the same embedder you started with), then `uv run ingest-notes` again.

## Potential future improvements

- Add metadata filtering (by date, directory, tags)
