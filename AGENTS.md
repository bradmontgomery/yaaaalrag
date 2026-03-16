# AI Agent Instructions for YAAAALRAG

This document provides context and guidelines for AI agents working on the YAAAALRAG project.

## Project Overview

YAAAALRAG is a completely offline RAG (Retrieval-Augmented Generation) system that provides semantic search over documents through the Model Context Protocol (MCP). It uses PostgreSQL with pgvector for storage and TF-IDF embeddings for search. It supports multiple file formats via pluggable extractors.

## Architecture

- **Database**: PostgreSQL 16+ with pgvector extension
- **Embeddings**: TF-IDF via scikit-learn (default), sentence-transformers (sbert), or Ollama
- **Protocol**: Model Context Protocol (MCP) for LLM integration
- **Storage**: Vectorizer persisted to `~/.yaaaalrag/vectorizer.pkl`
- **Configuration**: `~/.yaaaalrag/config.ini`

## Key Components

1. `yaaaalrag/setup_db.py` - Database initialization and configuration setup
2. `yaaaalrag/ingest_notes.py` - Document ingestion and embedding generation
3. `yaaaalrag/server.py` - MCP server providing `search_notes` tool
4. `yaaaalrag/extractors/` - Pluggable text extraction for multiple file formats

## Development Standards

### Python Standards

- Use `uv` for dependency management and script execution
- Use `ruff` for linting and formatting
- Follow PEP-8 with 120 character line length
- Include type hints and docstrings
- Maintain 80%+ test coverage
- Never silence exceptions without specific handling
- Use appropriate logging levels

### Code Quality Tools

- `make test` - Run pytest
- `make lint` - Check code with ruff
- `make format` - Format code and fix imports
- `make coverage` - Run tests with coverage report
- `make clean` - Remove cache and artifacts

### Testing

- Tests located in `tests/` directory
- Use pytest with async support (`pytest-asyncio`)
- Mock external dependencies (database, file I/O) judiciously
- Never fabricate test results

## Important Constraints

- **Offline-first**: No external API calls required. Sentence-transformers downloads the model on first use, then runs fully offline
- **Embedding options**: TF-IDF (default, keyword-based), sbert (semantic, offline after first download), Ollama (semantic, requires running server)
- **PostgreSQL required**: pgvector extension must be available
- **Python 3.13+**: Required for modern type hints and features

## Common Tasks

### Adding New Features

1. Update relevant module in `yaaaalrag/`
2. Add tests in `tests/`
3. Update README.md if user-facing
4. Run `make lint` and `make format`
5. Verify `make coverage` meets 80% threshold

### Database Changes

1. Update schema in `setup_db.py`
2. Consider migration path for existing installations
3. Update configuration documentation

### MCP Protocol Changes

1. Modify `server.py`
2. Test with MCP client (e.g., Claude Desktop)
3. Update usage examples in README.md

## Configuration

Key settings in `~/.yaaaalrag/config.ini`:

- `database.connection` - PostgreSQL connection string
- `ingestion.directories` - Paths to document directories (comma-separated)
- `ingestion.extensions` - File extensions to index (comma-separated, default: `.md, .txt`)

## Potential Improvements

When suggesting enhancements, consider:

- Document chunking for large files
- Incremental updates vs. full re-ingestion
- Metadata filtering (date, directory, tags)
- Alternative embedding models (with offline constraint)

## Dependencies

Core:
- psycopg2-binary (PostgreSQL adapter)
- scikit-learn (TF-IDF embeddings)
- mcp (Model Context Protocol)
- rich (CLI output)
- requests (HTTP client)

Optional (format-specific extractors):
- beautifulsoup4 (HTML extraction)
- pdfplumber (PDF extraction)
- python-docx (DOCX extraction)
- openpyxl (XLSX extraction)
- python-pptx (PPTX extraction)
- odfpy (OpenDocument extraction)

Dev:
- ruff (linting/formatting)
- pytest + pytest-asyncio (testing)
- pytest-cov (coverage reporting)

## Project Structure

```
yaaaalrag/
├── yaaaalrag/          # Main package
│   ├── __init__.py
│   ├── config.py       # Configuration management
│   ├── setup_db.py     # Database setup
│   ├── ingest_notes.py # Document ingestion
│   ├── server.py       # MCP server
│   └── extractors/     # Pluggable text extraction
│       ├── __init__.py # Registry and convenience functions
│       ├── base.py     # Extractor protocol
│       ├── text.py     # Plain text / Markdown
│       ├── html.py     # HTML (beautifulsoup4)
│       ├── pdf.py      # PDF (pdfplumber)
│       ├── office.py   # MS Office (python-docx, openpyxl, python-pptx)
│       └── odf.py      # OpenDocument (odfpy)
├── tests/              # Test suite
├── config.ini.example  # Configuration template
├── pyproject.toml      # Project metadata and dependencies
├── pytest.ini          # Pytest configuration
├── Makefile            # Development tasks
└── README.md           # User documentation

~/.yaaaalrag/           # User data directory
├── config.ini          # User configuration
└── vectorizer.pkl      # Fitted TF-IDF vectorizer
```

## Claude Code Plugin Structure

This project is packaged as a Claude Code plugin. The plugin files are:

- `.claude-plugin/plugin.json` — Plugin manifest (name, version, description, author). This is what Claude Code reads to identify the plugin.
- `.mcp.json` — MCP server configuration at the repo root. Uses `${CLAUDE_PLUGIN_ROOT}` so `uv` resolves the project from the plugin's cached install location. Defines the `notes-rag` server entry.
- `skills/search-notes/SKILL.md` — Skill definition with YAML front matter and Markdown instructions. Teaches Claude when and how to use the `search_notes` tool.
- `docs/plugin.md` — User-facing plugin documentation (installation, setup, troubleshooting).

When modifying the MCP server or tool interface, remember to update the skill file if the tool name or behavior changes.

## Notes for AI Agents

- Always check existing tests before modifying code
- Respect the offline-first constraint
- Use `uv run` for all Python commands
- Follow the established patterns in existing code
- When in doubt, prioritize simplicity over complexity
