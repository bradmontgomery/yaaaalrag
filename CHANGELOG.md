# Changelog

This project follows [Semantic Versioning](https://semver.org) and the
[Keep a Changelog](https://keepachangelog.com) format. Before 1.0, minor versions may contain breaking changes.

## [0.7.0] - Unreleased

The first public release.

### Upgrading from 0.6

1. Install with `uv tool install --managed-python yaaaalrag`, plus any extras you use.
2. In `~/.yaaaalrag/config.ini`, move any comment that follows a value onto its own line. Change `log_file` to
   `yaaaalrag.log` to keep the log private.
3. If you relied on notes repositories being updated automatically, set `git_pull = true` under `[ingestion]`.
4. Rebuild the index: `yaaaalrag reset --recreate`, then `yaaaalrag ingest`.
5. In your MCP client, change the command to `yaaaalrag` with the argument `serve`.

### Changed

- **Breaking:** One `yaaaalrag` command replaces five. `setup-db`, `ingest-notes`, `query-notes`, `reset-db` and
  `mcp-server` are now `yaaaalrag setup`, `ingest`, `search`, `reset` and `serve`.
- **Breaking:** Indexes from earlier versions must be rebuilt.
- **Breaking:** Ingesting no longer runs `git pull` unless `git_pull = true`, and then only fast-forwards.
- **Breaking:** Invalid settings are errors. They used to be silently replaced by defaults.
- Keyword search matches any of the words in a query, not only documents containing all of them.
- Results that have nothing in common with the query are left out.
- Relative paths in the config are relative to the config file, and `~` is expanded.
- Python 3.11 and later are supported. Previously 3.13 was required.

### Added

- `yaaaalrag status`.
- `max_file_size_mb`, `git_pull` and log `level` settings.
- `vector_quantization` now really reduces storage.
- Changing the chunk settings re-indexes files automatically.

### Fixed

- TF-IDF vectors went stale after each incremental ingest, so older documents gradually stopped matching.
- A missing notes directory, or a file that couldn't be read, caused its documents to be removed from the index.
- An interrupted ingest could leave documents permanently half-indexed.
- A running MCP server returned wrong results after a re-ingest.
- Punctuation in a query, as in `covid-19`, disabled keyword search on SQLite.
- A `%` in the PostgreSQL connection string caused a crash.
- Database errors could be mistaken for an empty index.

### Security

- The saved embedder is JSON. Earlier versions loaded a pickle, which could run code if the file was tampered with.
- The server log moved from `/tmp` to a private file, and leaves out search queries unless `level = debug`.
- Hidden folders such as `.git`, and symlinks that lead outside a notes directory, are no longer indexed.
- The Claude Code skill may only run `yaaaalrag search`, not any shell command.

[0.7.0]: https://github.com/bradmontgomery/yaaaalrag/releases/tag/0.7.0
