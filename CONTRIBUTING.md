# Contributing

Thanks for helping! Bug reports, documentation fixes and code are all welcome. For anything large, please open an issue
first so we can agree on the approach. Everyone taking part is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).

Please report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Getting set up

You need [uv](https://docs.astral.sh/uv/), which installs Python for you.

```bash
git clone https://github.com/bradmontgomery/yaaaalrag.git
cd yaaaalrag
make install
make check
```

`make check` runs the same checks as CI: linting, formatting, types and tests. To run most of them on each commit, use
`uv run pre-commit install`.

To try your changes without touching your real index, use a separate config file:

```bash
uv run yaaaalrag setup --config /tmp/demo/config.ini
```

## PostgreSQL tests

These are skipped unless you point them at a disposable database. Its tables are dropped, so its name must contain
"test":

```bash
docker run -d --name yaaaalrag-test -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=yaaaalrag_test pgvector/pgvector:pg16
export YAAAALRAG_TEST_PG_DSN="host=localhost user=postgres password=postgres dbname=yaaaalrag_test"
uv run pytest
```

CI always runs them.

## Pull requests

- Add a test that fails without your change. Prefer real files and SQLite over mocks.
- Update the README and the config template if users will notice the change.
- Add a line under the unreleased version in `CHANGELOG.md`.
- Keep the default install light. New dependencies should usually be optional extras.

[ARCHITECTURE.md](ARCHITECTURE.md) explains the design, and how to add an embedder or file format.

## Releasing

1. Set the version in `yaaaalrag/__init__.py` and `.claude-plugin/plugin.json`, and date the changelog entry.
2. Merge to `main`, then push a tag with the same version, such as `0.7.0`.
3. Approve the `pypi` deployment in GitHub Actions.
