# Architecture

Local RAG server implementing the Model Context Protocol (MCP) for semantic search over markdown notes.

## System Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Markdown Files │────▶│  Ingestion CLI   │────▶│  PostgreSQL/pgvector│
└─────────────────┘     │  (Pluggable      │     │  (documents table)  │
                        │   embedder)      │     │  (dynamic dimension)│
                        └──────────────────┘     └──────────┬──────────┘
                                                            │
                        ┌──────────────────┐                │
                        │   MCP Server     │◀───────────────┘
                        │  (stdio-based)   │
                        └────────┬─────────┘
                                 │
                        ┌────────▼─────────┐
                        │   MCP Client     │
                        │  (Claude, etc.)  │
                        └──────────────────┘
```

## Components

### Embeddings Layer (`yaaaalrag/embeddings/`)
- **Protocol-based design** - `Embedder` protocol defines common interface
- **TfidfEmbedder** - TF-IDF implementation (scikit-learn based)
- **Factory pattern** - `get_embedder()` and `load_embedder()` for instantiation
- **Pluggable** - Easy to add new embedding models by implementing protocol

### Database Layer
- **PostgreSQL** with **pgvector** extension
- `documents` table: file_path, content, embedding (vector(N)), metadata (JSONB)
  - Vector dimension N is determined by selected embedder
  - IVFFlat index for cosine similarity search

### Ingestion (`ingest_notes.py`)
- Scans configured directories for `.md` files
- Loads embedder model from config (default: `tfidf`, optional: `ollama`)
- **Incremental Ingestion**:
  - Calculates SHA-256 hash of file content
  - Compares with stored hash in database
  - Only processes changed/new files; deletes removed files
- Fits embedder on corpus (for TF-IDF), saves to `~/.yaaaalrag/vectorizer.pkl`
- Generates embeddings for changed documents
- Updates database with new content, hash, and embedding

### MCP Server (`server.py`)
- Exposes `search_notes` tool via MCP protocol
- Loads embedder model for query embedding
- Returns top-k results by cosine similarity
- Lazy-loads embedder on first search query

### Configuration (`config.ini`)
- Database connection, ingestion directories, logging
- **Embedder model** - Selectable embedding implementation (e.g., `model = tfidf`)
- **Vectorizer path** - Location to save/load fitted embedder

## Data Flow

1. **Ingest**: Files → Embedder.fit() → Embedder (saved to disk) → Documents with embeddings → PostgreSQL
2. **Search**: Query → Embedder.embed() → pgvector similarity → Results

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Pluggable embedders | Enable alternative models without refactoring core logic |
| Protocol-based interface | Type-safe, testable embedder implementations |
| TF-IDF default | Offline operation, no model downloads |
| Dynamic dimensions | Adapter schema to embedder capabilities |
| Incremental ingestion | Performance for large note collections |
| Stdio MCP transport | Standard MCP client compatibility |
| Lazy embedder loading | Server startup time independent of model size |

## Extension Guide

### Adding a New Embedding Model

1. **Implement the Embedder protocol** in `yaaaalrag/embeddings/new_model.py`:
   ```python
   class NewEmbedder:
       @property
       def dimension(self) -> int:
           """Return vector dimension."""
           ...
       
       def fit(self, documents: list[str]) -> None:
           """Fit embedder on corpus."""
           ...
       
       def embed(self, text: str) -> list[float]:
           """Embed text to vector."""
           ...
       
       def save(self, path: Path) -> None:
           """Persist to disk."""
           ...
       
       @classmethod
       def load(cls, path: Path) -> "NewEmbedder":
           """Load from disk."""
           ...
   ```

2. **Register in embeddings package** (`yaaaalrag/embeddings/__init__.py`):
   ```python
   _EMBEDDER_REGISTRY = {
       "tfidf": TfidfEmbedder,
       "new_model": NewEmbedder,  # Add here
   }
   ```

3. **Add tests** in `tests/test_embeddings.py` following existing patterns

4. **Update config.ini** to use new model:
   ```ini
   [embedding]
   model = new_model
   ```

## Project Structure

```
yaaaalrag/
├── embeddings/              # Pluggable embeddings layer
│   ├── __init__.py         # Factory functions
│   ├── base.py             # Embedder protocol
│   └── tfidf.py            # TF-IDF implementation
├── ingest_notes.py         # Note ingestion CLI
├── server.py               # MCP server
└── setup_db.py             # Database initialization

tests/
├── test_embeddings.py      # Embeddings abstraction tests
├── test_server.py          # Server tests
└── test_json_parsing_errors.py

~/.yaaaalrag/
├── config.ini              # User configuration
└── vectorizer.pkl          # Fitted embedder (serialized)
```
