# Architecture

Local RAG server implementing the Model Context Protocol (MCP) for semantic search over documents.

## System Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│    Documents     │────▶│  Ingestion CLI   │────▶│  PostgreSQL/pgvector│
│  (md, txt, pdf,  │     │  (Pluggable      │     │  (documents table)  │
│  html, docx, etc)│     │   embedder &     │     │  (dynamic dimension)│
│                  │     │   extractors)    │     │                     │
└─────────────────┘     └──────────────────┘     └──────────┬──────────┘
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

### Extractors Layer (`yaaaalrag/extractors/`)
- **Protocol-based design** - `Extractor` protocol defines common interface
- **Built-in extractors** - TextExtractor (md, txt), HtmlExtractor, PdfExtractor, Office & ODF extractors
- **Registry pattern** - `get_extractor()` maps file extensions to extractor instances
- **Optional dependencies** - Format-specific libraries installed as extras (e.g., `pip install yaaaalrag[pdf]`)
- **Graceful degradation** - Missing optional deps raise `ExtractionError` with install instructions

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
- Scans configured directories for files matching configured extensions
- Uses extractors to convert documents to plain text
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
- **File extensions** - Configurable list of file types to ingest

## Data Flow

1. **Ingest**: Files → Embedder.fit() → Embedder (saved to disk) → Documents with embeddings → PostgreSQL
2. **Search**: Query → Embedder.embed() → pgvector similarity → Results

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Pluggable embedders | Enable alternative models without refactoring core logic |
| Pluggable extractors | Support new file formats without modifying ingestion logic |
| Protocol-based interface | Type-safe, testable embedder and extractor implementations |
| TF-IDF default | Offline operation, no model downloads |
| Dynamic dimensions | Adapter schema to embedder capabilities |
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
│   └── tfidf.py            # TF-IDF implementation
├── config.py               # Configuration management
├── ingest_notes.py         # Document ingestion CLI
├── server.py               # MCP server
└── setup_db.py             # Database initialization

tests/
├── test_extractors.py      # Extractor tests
├── test_embeddings.py      # Embeddings abstraction tests
├── test_ingest.py          # Ingestion tests
├── test_server.py          # Server tests
├── test_setup_db.py        # Database setup tests
└── test_json_parsing_errors.py

~/.yaaaalrag/
├── config.ini              # User configuration
└── vectorizer.pkl          # Fitted embedder (serialized)
```
