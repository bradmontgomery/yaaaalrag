# CLAUDE.md

@AGENTS.md

AGENTS.md (imported above) covers standards, layout and common tasks. This file adds what it lacks. Where the two
disagree, follow this file. See `ARCHITECTURE.md` for design rationale and the guide to adding embedders and extractors.

## What this project is for

Private, offline search over one person's own notes, used mostly by coding agents through MCP. When weighing a change:

- **Document content never leaves the machine.** No telemetry, hosted APIs or cloud embedders. The only expected network
  use is the one-time sbert model download, the user's Ollama server, and `git pull` on their notes repos.
- **The default install must just work**: SQLite + TF-IDF, with no server, driver or model download. Anything heavier
  is an optional extra in `pyproject.toml`, with a clear error when it's missing.
- **Wrong results are worse than errors.** Refuse to search or ingest rather than return meaningless rankings.
- Personal scale (up to ~100K chunks). Prefer simple and exact over scalable and approximate.

## Commands

```bash
make install                                    # uv sync, including the dev group
make check                                      # everything CI checks: lint, formatting, tests
uv run pytest tests/test_chunking.py -k name    # a single file or test
make format
```

Tests run with `HOME` pointed at a temp directory (`tests/conftest.py`). PostgreSQL contract tests are skipped unless
`YAAAALRAG_TEST_PG_DSN` names a disposable database with "test" in its name; CI always runs them. Prefer real files and
SQLite over mocks in new tests.

## Don't touch the user's real data

The app commands act on `~/.yaaaalrag/`, the user's live index. `reset-db` deletes it, and `ingest-notes` modifies it and
runs `git pull` in their notes directories. Don't run either against the real home directory unless asked. To try things
out, use a throwaway home:

```bash
export DEMO=$(mktemp -d)
uv run env HOME=$DEMO setup-db      # then set [ingestion] directories in $DEMO/.yaaaalrag/config.ini
uv run env HOME=$DEMO ingest-notes
uv run env HOME=$DEMO query-notes "search terms"
```

## How it fits together

```
ingest-notes:          extractors -> chunking -> embeddings -> backends
search_notes (MCP) /
query-notes (CLI):     embed query -> backend.search + backend.search_lexical -> retrieval.py (RRF)
```

`embeddings/`, `extractors/` and `backends/` each have a Protocol in `base.py` and a registry or factory in
`__init__.py`. Add implementations there instead of branching in callers.

## Rules that are easy to break

- **Search logic exists twice**, in `server.py` (`search_notes`) and `query_notes.py` (`run_query`). Results must stay
  identical, so change both.
- **Never write to stdout in `server.py`** or anything it calls. Stdout carries the MCP stdio protocol; use `logging`.
  The `rich` `print` calls are fine in the CLI commands only.
- **Keep the embedder-identity guard** (`get_embedder_info` / `set_embedder_info`). Vectors from different models aren't
  comparable even when their dimensions match. The model-identifier logic is repeated in `server.py`, `query_notes.py`
  and `ingest_notes.py`, so a new embedder needs all three, plus the dimension lookup in `setup_db.py` and `reset_db.py`.
- **One file is many rows.** Chunks share `file_path` and `content_hash`, so `file_path` must not be unique.
- **Schema lives in each backend's `setup_database()`**, not `setup_db.py`. Tables use `CREATE TABLE IF NOT EXISTS`, so
  existing databases don't pick up changes without `reset-db --recreate`. Keep both backends and `drop_all()` in step.
- **SQLite rows are linked by rowid** across `documents`, `vec_documents` and `documents_fts`. Triggers sync only the
  FTS table; vectors must be inserted and deleted explicitly.
- **Scores aren't comparable across modes.** Hybrid `Score` is RRF (about 0.03 at best); dense-only is `Similarity`.
  Don't add score thresholds that assume a 0-1 scale.

## Configuration

A new setting needs a default in `DEFAULT_CONFIG` and a property in `config.py`, plus an entry in `config.ini.example`.
`ingestion.directories` is **one path per line**, not comma-separated; `ingestion.extensions` is comma-separated.

## Keep in sync

- Tool name, arguments or output format: `skills/search-notes/SKILL.md`, `README.md`, `docs/plugin.md`
- Version bump: `pyproject.toml`, `.claude-plugin/plugin.json`, `uv.lock`
