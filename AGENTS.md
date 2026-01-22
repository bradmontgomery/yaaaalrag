# AI Agent Instructions for YAAAALRAG

This document provides context and guidelines for AI agents working on the YAAAALRAG project.

## Project Overview

YAAAALRAG is a completely offline RAG (Retrieval-Augmented Generation) system that provides semantic search over markdown notes through the Model Context Protocol (MCP). It uses PostgreSQL with pgvector for storage and TF-IDF embeddings for search.

## Architecture

- **Database**: PostgreSQL 16+ with pgvector extension
- **Embeddings**: TF-IDF via scikit-learn (384-dimensional vectors)
- **Protocol**: Model Context Protocol (MCP) for LLM integration
- **Storage**: Vectorizer persisted to `~/.yaaaalrag/vectorizer.pkl`
- **Configuration**: `~/.yaaaalrag/config.ini`

## Key Components

1. `yaaaalrag/setup_db.py` - Database initialization and configuration setup
2. `yaaaalrag/ingest_notes.py` - Note ingestion and embedding generation
3. `yaaaalrag/server.py` - MCP server providing `search_notes` tool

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

- **Offline-first**: No external API calls or model downloads
- **TF-IDF only**: Don't suggest transformer models without discussing trade-offs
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
- `ingestion.directories` - Paths to markdown notes (comma-separated)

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

Dev:
- ruff (linting/formatting)
- pytest + pytest-asyncio (testing)
- pytest-cov (coverage reporting)

## Project Structure

```
yaaaalrag/
├── yaaaalrag/          # Main package
│   ├── __init__.py
│   ├── setup_db.py     # Database setup
│   ├── ingest_notes.py # Note ingestion
│   └── server.py       # MCP server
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

## Notes for AI Agents

- Always check existing tests before modifying code
- Respect the offline-first constraint
- Use `uv run` for all Python commands
- Follow the established patterns in existing code
- When in doubt, prioritize simplicity over complexity
