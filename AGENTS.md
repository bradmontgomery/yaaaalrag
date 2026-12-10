# AI Agent Instructions for YAAAALRAG

YAAAALRAG is private, offline search over one person's own documents, used from the terminal and by AI assistants
through MCP. `ARCHITECTURE.md` describes the modules, the data flow, and how to add embedders and file formats.

## Priorities

When weighing a change, in this order:

1. **Document content never leaves the machine** unless the user configures it. No telemetry, hosted APIs or cloud
   embedders. The README lists everything that uses the network; keep that list complete.
2. **Wrong results are worse than errors.** Refuse to search or ingest rather than return meaningless rankings.
3. **The default install just works**: SQLite and TF-IDF, with no server, driver or model download. Anything heavier is
   an optional extra, with a clear `MissingDependencyError` when it's absent.
4. **Simple over scalable.** The target is one person's notes, up to about 100,000 chunks.

## Commands

```bash
make install                                    # dependencies, including the dev group
make check                                      # everything CI checks: lint, formatting, types, tests
uv run pytest tests/test_chunking.py -k name    # a single file or test
make format
```

Use `uv run` for all Python commands.

## Don't touch the user's real data

`~/.yaaaalrag/` is the user's live index. `yaaaalrag reset` deletes it and `yaaaalrag ingest` changes it. Don't run
either on it unless asked. To try things out, pass a throwaway config to every command; its index, embedder and log are
created next to it:

```bash
uv run yaaaalrag setup --config /tmp/demo/config.ini
```

The test suite redirects `HOME` in `tests/conftest.py`, before the package is imported. Keep it that way.

## Rules that are easy to break

- **Never write to stdout in `server.py` or anything it calls.** Stdout carries the MCP protocol. Use `logging` there,
  and the helpers in `console.py` only in command-line code.
- **Search logic belongs in `search.py`**, which the server and the CLI share.
- **Never turn a database error into an empty result.** Callers would take it to mean nothing is indexed.
- **Write to the index only through `apply_changes()`**, which is a single transaction.
- **Change `SCHEMA_VERSION` when stored data changes meaning**, and update both backends, including `drop_all()`.
- **Don't log queries or document text** above debug level.
- **Don't threshold on hybrid scores.** They're rank-based, with a maximum of about 0.03.
- **Errors meant for users** subclass `YaaaalragError` and say what to do next. Let unexpected ones propagate.

## Tests

- Add a test that fails without the change. Prefer the `project` fixture, with real files and SQLite, over mocks.
- Coverage must stay at 90% or more, measured in CI with PostgreSQL.
- PostgreSQL tests are skipped unless `YAAAALRAG_TEST_PG_DSN` is set. If you change that backend and can't run them,
  say so.

## Keep in sync

- New setting: `DEFAULT_CONFIG` and a property in `config.py`, and the template in `yaaaalrag/templates/`
- Tool or result format: `skills/search-notes/SKILL.md`, `README.md`, `docs/plugin.md`
- Anything users notice: `CHANGELOG.md`
- Version: `yaaaalrag/__init__.py` and `.claude-plugin/plugin.json`
