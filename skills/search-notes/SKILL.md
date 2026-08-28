---
name: search-notes
description: >
  Search the user's local knowledge base using yaaaalrag.
  Activate when the user asks questions that could be answered
  by their personal notes, documentation, or ingested files,
  or when context from local documents would improve a response.
allowed-tools: mcp__yaaaalrag__notes-rag__search_notes, mcp__notes-rag__search_notes, Bash
---

# Search Notes

Find relevant content from the user's locally ingested documents. There are two
ways in, backed by identical retrieval logic:

1. **MCP tool `search_notes`** — preferred. Use it whenever it is available.
2. **`query-notes` CLI** — fallback, for when the MCP server isn't connected.

## Choosing an access method

- **Default to the MCP tool.** The server caches the loaded embedder across
  calls, so repeated searches skip the model-load cost that the CLI pays
  every time.
- **Fall back to the CLI** when the MCP tool is not in your tool list, or when a
  call fails with a connection/transport error (the server failed to start or
  the connection closed). A search that returns "No results found" is a *valid
  result*, not a failure — do not fall back for that.
- Never use both for the same query. They return the same results.

## Option 1: MCP tool (preferred)

Call `search_notes` with:

- `query` (string, required)
- `limit` (integer, optional, default 5)

The tool name depends on how yaaaalrag was installed. Both forms are allowed;
use whichever one is actually in your tool list:

`mcp__yaaaalrag__notes-rag__search_notes`
: Installed as a Claude Code **plugin** — the server is namespaced under the
  plugin name from `.claude-plugin/plugin.json`.

`mcp__notes-rag__search_notes`
: Registered from the repo's project-scoped `.mcp.json`, or configured by
  hand in the user's MCP settings.

The `notes-rag` segment is the server name from `.mcp.json`; a user who
renamed it there will see their own name in its place.

## Option 2: query-notes CLI (fallback)

Run from the yaaaalrag repo:

```bash
uv run --directory /path/to/yaaaalrag query-notes "search terms" --limit 5
```

Flags:

- `--limit N` — number of results (default 5)
- `--config PATH` — alternate config file (default `~/.yaaaalrag/config.ini`)

**Backend extras.** The CLI needs the driver for the configured backend. If it
exits with `PostgreSQL backend requires psycopg2 to be installed`, re-run with
the matching extra:

```bash
uv run --directory /path/to/yaaaalrag --extra postgresql query-notes "search terms"
```

The `sqlite` backend needs no extra. The first run in a while may spend a few
seconds building the package before printing results.

## How to formulate queries

- Use concise keyword phrases, not full sentences
- Focus on the key terms that would appear in the document
- Example: instead of "What did I write about deploying to AWS?", search for
  "AWS deployment" or "deploy AWS"

## Interpreting results

Each result is three lines: the source file path, a score line, and the first
500 characters of the matching chunk. **Read the score line's label — the two
labels are on completely different scales.**

`Score`
: Hybrid search (dense + lexical, fused with Reciprocal Rank Fusion). This is
  the default. RRF scores are rank-based, not similarity: with the default
  `rrf_k = 60`, a top result caps out around 0.03 and typical values are
  0.01–0.03. **Do not treat a low number as low quality.** Judge relevance by
  rank order and by reading the content preview, not by the magnitude.

`Similarity`
: Dense-only cosine similarity, shown when `hybrid_search = false`. Range 0–1;
  above 0.3 is usually relevant, below 0.1 is likely noise.

The file path shows the source document, so you can cite it in your answer.

## Multi-query strategy

If results look off-topic after reading the previews, reformulate with
different keywords or split the question into several targeted searches.
Because hybrid scores are not calibrated, use the previews — not a score
threshold — to decide whether to search again.

## Limitations

- **Embedding model.** The default is TF-IDF (keyword-based), where exact
  keyword overlap matters more than meaning. The user may have configured
  `sbert` or `ollama` embeddings instead, which handle paraphrase better.
- **Index freshness.** Only documents ingested via `uv run ingest-notes` are
  searchable. Recently created or edited files may not be indexed yet.
- **Embedder mismatch.** If a search errors with `Embedder mismatch`, the
  database was built with a different embedder than `config.ini` now names.
  Tell the user to re-run `ingest-notes`, or `reset-db --recreate` to switch
  embedders. Don't attempt the fix yourself.
- Results are capped at the requested limit (default 5).
