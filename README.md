# 💾 YAAAALRAG

**Yet another attempt at a local RAG.** Private, offline search over your own notes and documents, from your terminal
or from any AI assistant that speaks the [Model Context Protocol](https://modelcontextprotocol.io) (MCP).

[![Tests](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml/badge.svg)](https://github.com/bradmontgomery/yaaaalrag/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/yaaaalrag)](https://pypi.org/project/yaaaalrag/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/bradmontgomery/yaaaalrag/blob/main/LICENSE.txt)

- **Runs on your computer.** No accounts, no API keys, no telemetry.
- **No server needed.** SQLite by default. PostgreSQL with pgvector if you'd rather.
- **Finds words, and meaning too.** Matches words by default. Add a [local model](#choosing-an-embedder) and "car" also
  finds "automobile".
- **Reads your files.** Markdown and plain text, plus HTML, PDF, Office and OpenDocument as optional extras.

## Quick start

You need macOS or Linux, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv tool install --managed-python yaaaalrag
yaaaalrag setup
```

`--managed-python` makes uv use its own build of Python. Some others, including the python.org installer for macOS, lack
the SQLite feature that yaaaalrag needs.

Open `~/.yaaaalrag/config.ini` and list your notes directories, one per line:

```ini
[ingestion]
directories =
    ~/notes
    ~/Documents/wiki
```

Then index them and search:

```bash
yaaaalrag ingest
yaaaalrag search "sourdough starter"
```

Run `yaaaalrag ingest` again whenever your notes change. Only differences are picked up.

## Connect an AI assistant

**Claude Code**, as a plugin that also teaches Claude when to search your notes:

```
/plugin marketplace add bradmontgomery/yaaaalrag
/plugin install yaaaalrag@yaaaalrag
```

See the [plugin guide](https://github.com/bradmontgomery/yaaaalrag/blob/main/docs/plugin.md) for details.

**Claude Desktop and other MCP clients**, with this configuration:

```json
{
  "mcpServers": {
    "notes-rag": {
      "command": "yaaaalrag",
      "args": ["serve"]
    }
  }
}
```

If the client can't find `yaaaalrag`, use the full path printed by `which yaaaalrag`.

The server offers one read-only tool, `search_notes`, which takes a `query` and an optional `limit` from 1 to 50.

> [!IMPORTANT]
> yaaaalrag itself keeps everything on your computer, but an assistant that calls `search_notes` receives the matching
> excerpts. If it uses a cloud model, those excerpts are sent to that provider.

## Commands

| Command | What it does |
|---|---|
| `yaaaalrag setup` | Creates the config file and an empty index |
| `yaaaalrag ingest` | Indexes new and changed documents, and removes deleted ones |
| `yaaaalrag search "words"` | Searches from the terminal. `--limit N` sets the number of results |
| `yaaaalrag status` | Shows your settings and what's indexed |
| `yaaaalrag reset` | Empties the index. Your files are never touched |
| `yaaaalrag serve` | Runs the MCP server. Your MCP client normally does this for you |

Every command accepts `--config PATH` to use a different config file, and so a separate index.

## File formats

Markdown (`.md`) and plain text (`.txt`) work out of the box. Others need an extra:

| Extra | Formats |
|---|---|
| `html` | `.html`, `.htm` |
| `pdf` | `.pdf` |
| `docx`, `xlsx`, `pptx` | `.docx`, `.xlsx`, `.pptx` |
| `odf` | `.odt`, `.ods`, `.odp` |
| `all-formats` | Everything above |

```bash
uv tool install --managed-python 'yaaaalrag[pdf,docx]'
```

Each install replaces the last, so list every extra you want. Then add the extensions to your config:

```ini
[ingestion]
extensions = .md, .txt, .pdf, .docx
```

Hidden files and folders, symlinks that lead outside your directories, and files over `max_file_size_mb` are skipped.

## Choosing an embedder

The embedder decides what counts as similar.

| `model` | Understands | Needs |
|---|---|---|
| `tfidf` (default) | Shared words | Nothing |
| `sbert` | Meaning: "car" finds "automobile" | The `sbert` extra, and a one-time download of about 90 MB |
| `ollama` | Meaning | A running [Ollama](https://ollama.com) server |

For anything beyond a quick try, `sbert` gives noticeably better results:

```bash
uv tool install --managed-python 'yaaaalrag[sbert]'
```

```ini
[embedding]
model = sbert
```

For Ollama, pull a model with `ollama pull nomic-embed-text`, then:

```ini
[embedding]
model = ollama
ollama_model = nomic-embed-text
```

Different embedders produce incompatible indexes. After switching, or after changing `tfidf_max_features` or
`vector_quantization`, rebuild yours:

```bash
yaaaalrag reset --recreate
yaaaalrag ingest
```

yaaaalrag refuses to search or ingest until you do, rather than return meaningless results.

## What uses the network

| When | What |
|---|---|
| First use of an sbert model | Downloads it from Hugging Face. Later runs are offline |
| `model = ollama` | Sends your text to `ollama_base_url`, which is your own computer by default |
| `git_pull = true` (off by default) | Runs `git pull --ff-only` in your notes repositories before ingesting |
| `backend = postgresql` | Connects to the server you configure |

Nothing else does. The [security policy](https://github.com/bradmontgomery/yaaaalrag/blob/main/SECURITY.md) covers what
yaaaalrag does and doesn't protect against.

## Configuration

The [config template](https://github.com/bradmontgomery/yaaaalrag/blob/main/yaaaalrag/templates/config.ini.example)
documents every setting. Comments must be on their own line. The ones you're most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `[ingestion] chunk_size` | `1000` | Documents are split into pieces of about this many characters. `0` disables splitting |
| `[ingestion] chunk_overlap` | `100` | Characters repeated between neighbouring pieces |
| `[embedding] tfidf_max_features` | `384` | Vocabulary size. Raise it to a few thousand for larger collections |
| `[retrieval] hybrid_search` | `true` | Combine vector and keyword search |
| `[database] vector_quantization` | `none` | `int8` makes SQLite vectors 4x smaller, `binary` 32x, at some cost in quality |

### PostgreSQL

SQLite is a good choice up to around 100,000 chunks. To use PostgreSQL 16+ with
[pgvector](https://github.com/pgvector/pgvector) instead:

```bash
uv tool install --managed-python 'yaaaalrag[postgresql]'
```

```ini
[database]
backend = postgresql
connection = dbname=notes_rag user=YOUR_USERNAME
```

Run `yaaaalrag setup` to create the database. For very large collections, set `vector_index = ivfflat` and run `setup`
again after ingesting.

## Understanding scores

By default, results are ranked by combining two lists with Reciprocal Rank Fusion. That `Score` reflects rank, not
quality, and never goes much above 0.03, so a small number doesn't mean a poor match. With `hybrid_search = false`
you'll see `Similarity` instead, from 0 to 1.

## Troubleshooting

Start with `yaaaalrag status`.

| Problem | Try |
|---|---|
| "Directory not found" | Reconnect the drive, or fix the path in `config.ini`. Nothing was removed from the index |
| "This index was created by an older version" | `yaaaalrag reset --recreate`, then `yaaaalrag ingest` |
| Results are missing or weak | Run `yaaaalrag ingest`, try other words, or switch to the `sbert` embedder |
| "Python was built without SQLite extension support" | `uv tool install --managed-python yaaaalrag` |
| The MCP tool returns errors | Look in `~/.yaaaalrag/yaaaalrag.log` |

## Contributing

Bug reports and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/bradmontgomery/yaaaalrag/blob/main/CONTRIBUTING.md) to get started, and
[ARCHITECTURE.md](https://github.com/bradmontgomery/yaaaalrag/blob/main/ARCHITECTURE.md) for how it works.

Licensed under [Apache 2.0](https://github.com/bradmontgomery/yaaaalrag/blob/main/LICENSE.txt).
