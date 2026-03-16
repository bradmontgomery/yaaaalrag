# Claude Code Plugin

yaaaalrag can be installed as a [Claude Code plugin](https://docs.anthropic.com/en/docs/claude-code/plugins), giving you:

- **Automatic MCP server startup** — the `search_notes` tool is available
  immediately when the plugin is enabled.
- **Built-in skill** — Claude auto-activates search when your questions could
  benefit from your local documents.
- **One-command install** — no manual MCP configuration needed.

## What you still need to do

The plugin starts the MCP server for you, but it does **not** set up the
database or ingest your documents. You are responsible for:

1. Installing PostgreSQL 16+ with the pgvector extension
2. Installing Python 3.13+ and [uv](https://docs.astral.sh/uv/)
3. Running `uv run setup-db` (creates the database and config file)
4. Editing `~/.yaaaalrag/config.ini` (set your directories, db connection, etc.)
5. Running `uv run ingest-notes` (index your documents — re-run periodically)
6. Optionally installing format-specific dependencies (`uv sync --extra pdf`,
   `uv sync --extra html`, etc.)

## Installation

### From the marketplace

```
/plugin marketplace add bradmontgomery/yaaaalrag
```

### Local testing

From the repo root:

```bash
claude --plugin-dir .
```

## First-time setup

1. Install the plugin (see above).
2. Clone the repo so you can run the setup commands:
   ```bash
   git clone https://github.com/bradmontgomery/yaaaalrag.git
   cd yaaaalrag
   uv sync
   ```
3. Initialize the database and config:
   ```bash
   uv run setup-db
   ```
4. Edit `~/.yaaaalrag/config.ini` — at minimum set `ingestion.directories` to
   point at your notes/docs folders.
5. Ingest your documents:
   ```bash
   uv run ingest-notes
   ```
6. Start a new Claude Code session. The `search_notes` tool should appear
   automatically. Ask Claude a question about your notes to verify.

## Troubleshooting

### "search_notes" tool not appearing

- Make sure the plugin is enabled: run `/plugin list` and check for `yaaaalrag`.
- Restart Claude Code after installing the plugin.

### Search returns errors about missing vectorizer

- You need to run `uv run ingest-notes` at least once to generate
  `~/.yaaaalrag/vectorizer.pkl`.

### Search returns errors about database connection

- Verify PostgreSQL is running: `sudo systemctl status postgresql`
- Check that `~/.yaaaalrag/config.ini` has the correct `database.connection`.
- Ensure the `notes_rag` database exists: `psql -l`

### No results or low-quality results

- Check that your documents are ingested: `psql notes_rag -c "SELECT COUNT(*) FROM documents;"`
- Re-run `uv run ingest-notes` if you've added new files.
- Try different search keywords — TF-IDF is keyword-based by default. Consider
  configuring `sbert` or `ollama` embeddings for semantic search.
