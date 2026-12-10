"""Shared pytest configuration and fixtures.

HOME is redirected to a throwaway directory *before* anything imports yaaaalrag,
because the package resolves ~/.yaaaalrag at import time. Without this, the test
suite can read the developer's real config and write to their real index.
"""

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

_REAL_HOME = Path.home()
_TEST_HOME = Path(tempfile.mkdtemp(prefix="yaaaalrag-tests-"))
os.environ["HOME"] = str(_TEST_HOME)
os.environ["USERPROFILE"] = str(_TEST_HOME)

PG_DSN_VAR = "YAAAALRAG_TEST_PG_DSN"


def pytest_sessionfinish(session, exitstatus):
    """Remove the throwaway home directory."""
    shutil.rmtree(_TEST_HOME, ignore_errors=True)


@pytest.fixture(scope="session")
def real_home() -> Path:
    """The developer's actual home directory, for asserting we never use it."""
    return _REAL_HOME


@pytest.fixture
def pg_dsn() -> str:
    """DSN of a disposable PostgreSQL database, or skip.

    Tests drop and recreate tables in this database, so the name must contain 'test'.
    """
    dsn = os.environ.get(PG_DSN_VAR)
    if not dsn:
        pytest.skip(f"set {PG_DSN_VAR} to run tests against a real PostgreSQL server")

    import psycopg2.extensions

    dbname = psycopg2.extensions.parse_dsn(dsn).get("dbname", "")
    if "test" not in dbname:
        pytest.fail(f"{PG_DSN_VAR} must name a disposable database containing 'test', got {dbname!r}")
    return dsn


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    """Provide a stub sentence_transformers module so tests don't need torch."""
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = None  # tests patch this attribute
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module
