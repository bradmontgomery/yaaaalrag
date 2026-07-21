# Architecture

Local RAG server implementing the Model Context Protocol (MCP) for semantic search over documents.

## System Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│    Documents     │────▶│  Ingestion CLI   │────▶│ SQLite/sqlite-vec   │
│  (md, txt, pdf,  │     │  (Chunking +     │     │  or PostgreSQL/     │
│  html, docx, etc)│     │   pluggable      │     │  pgvector           │
│                  │     │   embedder &     │     │  (documents table,  │
│                  │     │   extractors)    │     │   dynamic dimension)│
└─────────────────┘     └──────────────────┘     └──────────┬──────────┘
                                                            │
                        ┌──────────────────┐                │
                        │   MCP Server     │◀───────────────┘
                        │  (stdio-based,   │
                        │  hybrid search)  │
                        └────────┬─────────┘
                                 │
                        ┌────────▼─────────┐
                        │   MCP Client     │
                        │  (Claude, etc.)  │
                        └──────────────────┘
```

## Components

### Extractors Layer (`yaaaalrag/extractors/`)
- **Protocol-based design** - `Extractor` protocol defines common interface
- **Built-in extractors** - TextExtractor (md, txt), HtmlExtractor, PdfExtractor, Office & ODF extractors
- **Registry pattern** - `get_extractor()` maps file extensions to extractor instances
- **Optional dependencies** - Format-specific libraries installed as extras (e.g., `pip install yaaaalrag[pdf]`)
- **Graceful degradation** - Missing optional deps raise `ExtractionError` with install instructions

### Chunking (`yaaaalrag/chunking.py`)
- `chunk_text(content, chunk_size, chunk_overlap)` splits documents into overlapping
  character-sized pieces (heading- and paragraph-aware, with a raw-slice fallback for
  oversized paragraphs) so embedders never silently truncate long documents
- `chunk_size <= 0` disables chunking (legacy one-row-per-document behavior)
- Each chunk becomes its own row, sharing the source file's path and content hash

### Embeddings Layer (`yaaaalrag/embeddings/`)
- **Protocol-based design** - `Embedder` protocol defines common interface
- **TfidfEmbedder** - TF-IDF implementation (scikit-learn based); vocabulary size
  (`tfidf_max_features`) is configurable and determines the vector dimension
- **SBERTEmbedder** - sentence-transformers implementation for true semantic search,
  fully offline after the initial model download (default model: `all-MiniLM-L6-v2`)
- **OllamaEmbedder** - semantic embeddings via a local Ollama server
- **Factory pattern** - `get_embedder()` and `load_embedder()` for instantiation
- **Pluggable** - Easy to add new embedding models by implementing protocol

### Database Layer (`yaaaalrag/backends/`)
- **SQLite** with the **sqlite-vec** extension (default) — zero setup, single file,
  FTS5 for lexical search when available
- **PostgreSQL** with the **pgvector** extension (optional) — GIN index (tsvector) for
  lexical search, optional IVFFlat index for approximate vector search
- `documents` table: file_path, content, embedding, metadata — one row per chunk
  (or per document if chunking is disabled); vector dimension is determined by the
  selected embedder
- `embedder_info` table: single-row record of the embedder/model/dimension used for
  the current data, checked before ingestion and search to prevent silently mixing
  vectors from different embedders

### Retrieval (`yaaaalrag/retrieval.py`)
- `reciprocal_rank_fusion()` merges dense (vector) and lexical (BM25-style) ranked
  result lists into one, using the standard RRF formula (`1 / (k + rank)`)
- Used by the MCP server when `hybrid_search = true` (the default); dense-only search
  is used otherwise

### Ingestion (`ingest_notes.py`)
- Scans configured directories for files matching configured extensions
- Uses extractors to convert documents to plain text
- Loads embedder model from config (`tfidf` default, or `sbert`/`ollama`)
- **Embedder-identity guard**: refuses to ingest if the DB's recorded embedder/model
  differs from the configured one (see `reset-db` below) — prevents silently mixing
  incompatible vector spaces
- **Incremental Ingestion**:
  - Calculates SHA-256 hash of each file's full content
  - Compares with stored hash in database
  - Only processes changed/new files; deletes removed files (all chunks of a file
    share its path and hash, so this works unchanged with chunking)
- Fits embedder on corpus (for TF-IDF), saves to `~/.yaaaalrag/vectorizer.pkl`
- Chunks changed documents (if `chunk_size > 0`) and generates embeddings per chunk
- Updates database with new content, hash, embedding, and chunk metadata

### Reset tooling (`reset_db.py`)
- `reset-db --truncate` (default): clears all rows, keeps schema/indexes — for
  re-ingesting cleanly with the same embedder
- `reset-db --recreate`: drops and rebuilds the schema from scratch — required when
  the embedder dimension changes, or to pick up a schema change (e.g. enabling
  chunking on an existing SQLite database, whose old schema uniquely constrained
  `file_path`)

### MCP Server (`server.py`)
- Exposes `search_notes` tool via MCP protocol
- Checks the embedder-identity guard before searching
- Loads embedder model for query embedding
- Runs dense search, and (if `hybrid_search = true`) lexical search, fusing both via
  Reciprocal Rank Fusion
- Lazy-loads embedder and backend on first search query

### Configuration (`config.ini`)
- Database connection, ingestion directories, logging
- **Embedder model** - Selectable embedding implementation (`model = tfidf|sbert|ollama`)
- **Vectorizer path** - Location to save/load fitted embedder
- **File extensions** - Configurable list of file types to ingest
- **Chunking** - `chunk_size` / `chunk_overlap` (characters; `chunk_size = 0` disables)
- **Vector index** - `vector_index = none|ivfflat` (PostgreSQL only)
- **Hybrid search** - `hybrid_search` / `rrf_k`

## Data Flow

1. **Ingest**: Files → chunk_text() → Embedder.fit()/embed() → Embedder (saved to disk)
   → Chunks with embeddings → SQLite/PostgreSQL
2. **Search**: Query → Embedder.embed() → dense similarity + (optional) lexical search
   → Reciprocal Rank Fusion → Results

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Pluggable embedders | Enable alternative models without refactoring core logic |
| Pluggable extractors | Support new file formats without modifying ingestion logic |
| Protocol-based interface | Type-safe, testable embedder and extractor implementations |
| TF-IDF default | Offline operation, no model downloads |
| Dynamic dimensions | Adapt schema to embedder capabilities |
| Character-based chunking | Avoids adding a tokenizer dependency |
| Chunking is opt-out, not opt-in | Whole-document embedding silently truncates long docs |
| No ANN index by default | Exact scan has perfect recall below ~100K rows/chunks |
| Hybrid search by default | Dense embeddings alone miss exact-term matches |
| Embedder-identity guard | Prevents silently mixing incompatible vector spaces |
| Incremental ingestion | Performance for large note collections |
| Stdio MCP transport | Standard MCP client compatibility |
| Optional dependencies | Keep base install lightweight; format support as extras |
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

### Adding a New File Format Extractor

1. **Implement the Extractor protocol** in `yaaaalrag/extractors/new_format.py`:
   ```python
   class NewFormatExtractor:
       @property
       def supported_extensions(self) -> list[str]:
           return [".xyz"]

       def extract(self, file_path: Path) -> str:
           """Extract plain text from file."""
           ...
   ```

2. **Add to the extractor classes list** in `yaaaalrag/extractors/__init__.py`:
   ```python
   _EXTRACTOR_CLASSES = [
       ...,
       NewFormatExtractor,  # Add here
   ]
   ```

3. **Add tests** in `tests/test_extractors.py` following existing patterns

4. **If the format requires external dependencies**, add them as an optional group in `pyproject.toml`:
   ```toml
   [project.optional-dependencies]
   xyz = ["xyz-parser"]
   ```

## Project Structure

```
yaaaalrag/
├── extractors/              # Pluggable text extraction layer
│   ├── __init__.py         # Registry and convenience functions
│   ├── base.py             # Extractor protocol
│   ├── text.py             # Plain text / Markdown extractor
│   ├── html.py             # HTML extractor (beautifulsoup4)
│   ├── pdf.py              # PDF extractor (pdfplumber)
│   ├── office.py           # MS Office extractors (python-docx, openpyxl, python-pptx)
│   └── odf.py              # OpenDocument extractors (odfpy)
├── embeddings/              # Pluggable embeddings layer
│   ├── __init__.py         # Factory functions
│   ├── base.py             # Embedder protocol
│   ├── tfidf.py            # TF-IDF implementation (configurable vocabulary size)
│   ├── sbert.py            # sentence-transformers implementation
│   └── ollama.py           # Ollama implementation
├── backends/                 # Pluggable database backends
│   ├── __init__.py         # Backend registry/factory
│   ├── base.py              # VectorDatabase protocol
│   ├── sqlite.py            # SQLite + sqlite-vec (+ FTS5 lexical search)
│   └── postgresql.py        # PostgreSQL + pgvector (+ GIN lexical search)
├── chunking.py              # Document chunking for ingestion
├── retrieval.py             # Reciprocal Rank Fusion for hybrid search
├── config.py                # Configuration management
├── ingest_notes.py          # Document ingestion CLI
├── reset_db.py              # Truncate/recreate the documents store
├── server.py                # MCP server
└── setup_db.py              # Database initialization

tests/
├── test_extractors.py      # Extractor tests
├── test_embeddings.py      # Embeddings abstraction tests
├── test_chunking.py        # Chunking tests
├── test_retrieval.py       # RRF fusion tests
├── test_ingest.py          # Ingestion tests
├── test_reset_db.py        # reset-db tests
├── test_server.py          # Server tests
├── test_setup_db.py        # Database setup tests
├── test_sqlite_backend.py  # SQLite backend tests
├── test_postgresql_backend.py  # PostgreSQL backend tests
└── test_json_parsing_errors.py

~/.yaaaalrag/
├── config.ini              # User configuration
└── vectorizer.pkl          # Fitted embedder (serialized)
```
