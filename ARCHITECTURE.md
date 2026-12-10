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

| Module | Responsibility |
|---|---|
| `cli.py` | The `yaaaalrag` command. Turns expected errors into messages and exit codes |
| `config.py` | Settings, defaults and validation |
| `scan.py` | Finds and reads files, and tells "deleted" apart from "couldn't be read" |
| `extractors/` | Convert file formats to plain text |
| `chunking.py` | Splits text on headings and paragraphs, with some overlap |
| `embeddings/` | Turn text into vectors: TF-IDF, sentence-transformers or Ollama |
| `ingest.py` | Works out what changed and updates the index |
| `index_info.py` | Records what an index was built with, and refuses mismatched settings |
| `backends/` | Storage and search: SQLite or PostgreSQL |
| `search.py` | The one search path, shared by the CLI and the MCP server |
| `retrieval.py` | Splits queries into words, and merges ranked lists |
| `server.py` | The MCP server |
| `setup.py`, `reset.py` | Create and empty the index |

## Data Flow

```
ingest:  scan → split into chunks → embed → backend.apply_changes()
search:  check index → embed query → vector search ┐
                                   keyword search ─┴→ Reciprocal Rank Fusion → results
```

## Keeping the index trustworthy

The index must never return misleading results. Four mechanisms ensure that:

**One transaction per change.** `apply_changes()` deletes, inserts and records the index's origin together, so a crash
leaves the previous state. A document is embedded completely before any of it is stored.

**A fingerprint of the vector space.** TF-IDF weights depend on every document, so refitting makes all earlier vectors
meaningless. Any change therefore rebuilds all TF-IDF vectors, which takes seconds. A hash of the fitted vocabulary is
stored in the index and compared with the saved embedder on each search. If an ingest ran meanwhile, the server reloads
the embedder; if they still differ, it refuses to search. Pretrained models have a fixed vector space, so with those
only changed files are embedded.

**Recorded settings.** `index_info` holds the embedder, model, dimension, quantization and schema version. A mismatch
with the config stops both ingesting and searching.

**Cautious deletion.** Documents are removed only if their directory was readable and the file was gone. A missing
directory aborts the run, and emptying the whole index needs `--allow-empty`.

## Storage

`documents` has one row per chunk. All chunks of a file share its path and content hash, so `file_path` isn't unique.
The hash covers the chunk settings too, so changing them re-indexes the file.

- **SQLite:** `documents`, `vec_documents` (sqlite-vec) and `documents_fts` (FTS5) share row ids. Triggers update the
  FTS table; vectors are managed explicitly.
- **PostgreSQL:** vectors are a column of `documents`, with a GIN index for full-text search.

Chunks without a usable vector, such as those with only unknown words, can still be found by keyword. There are no
migrations: when `SCHEMA_VERSION` changes, the index is rebuilt from the original files.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SQLite and TF-IDF by default | Works offline, with no server or model download |
| Optional dependencies as extras | Keeps the base install light |
| JSON for the TF-IDF state | Unlike pickle, loading it can't run code |
| Character-based chunking, on by default | Needs no tokenizer, and models silently ignore the end of long text |
| Exact vector search by default | Perfect recall, and fast enough below about 100,000 chunks |
| Hybrid search by default | Vector search alone misses exact terms such as codenames |
| Invalid settings are errors | A silent default hides the mistake |

## Extension Guide

### Adding a New Embedding Model

1. Implement the `Embedder` protocol from `embeddings/base.py` in a new module:
   ```python
   class NewEmbedder:
       @property
       def dimension(self) -> int: ...

       @property
       def fingerprint(self) -> str: ...  # must change whenever old vectors stop being comparable

       def embed_many(self, texts: Sequence[str]) -> list[list[float]]: ...
   ```
2. Add it to `create_embedder()` in `embeddings/__init__.py`.
3. Add its name to `Config.embedder_model`, and its model setting to `Config.model_identifier`, in `config.py`.
4. Add tests in `tests/test_embeddings.py`, and document it in the README and the config template.

Import heavy packages when they're first used, and raise `MissingDependencyError` if they aren't installed.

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
