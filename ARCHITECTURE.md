# Architecture

Local RAG server implementing the Model Context Protocol (MCP) for semantic search over markdown notes.

## System Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Markdown Files │────▶│  Ingestion CLI   │────▶│  PostgreSQL/pgvector│
└─────────────────┘     │  (TF-IDF embed)  │     │  (documents table)  │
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

### Database Layer
- **PostgreSQL** with **pgvector** extension
- `documents` table: file_path, content, embedding (vector(384)), metadata (JSONB)
- IVFFlat index for cosine similarity search

### Ingestion (`ingest_notes.py`)
- Scans configured directories for `.md` files
- Fits TF-IDF vectorizer on corpus, saves to `vectorizer.pkl`
- Truncates and re-inserts all documents (full refresh)

### MCP Server (`mcp_rag_server.py`)
- Exposes `search_notes` tool via MCP protocol
- Loads shared TF-IDF vectorizer for query embedding
- Returns top-k results by cosine similarity

### Configuration (`config.ini`)
- Database connection, ingestion directories, vectorizer path, logging

## Data Flow

1. **Ingest**: Files → TF-IDF (384-dim) → PostgreSQL
2. **Search**: Query → TF-IDF → pgvector similarity → Results

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| TF-IDF over transformers | Offline operation, no model downloads |
| 384 dimensions | Matches common embedding sizes |
| Full re-ingestion | Simplicity over incremental updates |
| Stdio MCP transport | Standard MCP client compatibility |
