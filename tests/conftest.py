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

# Imported only now that HOME is safe
from yaaaalrag.backends import get_backend  # noqa: E402
from yaaaalrag.config import Config  # noqa: E402
from yaaaalrag.errors import YaaaalragError  # noqa: E402
from yaaaalrag.ingest import IngestResult, ingest  # noqa: E402
from yaaaalrag.reset import reset  # noqa: E402
from yaaaalrag.search import Searcher  # noqa: E402
from yaaaalrag.setup import create_index  # noqa: E402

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


class Project:
    """A throwaway config file, notes directory and index."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.notes = root / "notes"
        self.notes.mkdir()
        self.config_path = root / "config.ini"
        self.configure()

    def configure(self, **sections: str) -> None:
        """Write config.ini. Each keyword is a section, and its value the settings in it."""
        sections = {"ingestion": f"directories =\n    {self.notes}", **sections}
        self.config_path.write_text("\n".join(f"[{name}]\n{body}\n" for name, body in sections.items()))

    @property
    def config(self) -> Config:
        return Config(self.config_path)

    def write(self, name: str, content: str) -> Path:
        path = self.notes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def ingest(self, **kwargs) -> IngestResult:
        return ingest(self.config, **kwargs)

    def search(self, query: str, limit: int = 5) -> list[str]:
        """Return the names of the matching files, best first."""
        return [Path(hit.file_path).name for hit in Searcher(self.config).search(query, limit).hits]

    def indexed(self) -> set[str]:
        """Return the names of all indexed files."""
        backend = get_backend(self.config)
        conn = backend.connect()
        try:
            return {Path(p).name for p in backend.get_existing_hashes(conn)}
        finally:
            backend.close(conn)


@pytest.fixture
def project(tmp_path) -> Project:
    """A project with an empty index and two notes on disk."""
    instance = Project(tmp_path)
    create_index(instance.config)
    instance.write("aws.md", "# AWS\nHow to deploy services to aws")
    instance.write("bread.md", "# Bread\nFeeding a sourdough starter")
    return instance


class FakeModel:
    """A stand-in for a pretrained model: counts a few letters, and can be told to fail."""

    def __init__(self) -> None:
        self.embedded: list[str] = []
        self.fail_on: str | None = None
        self.letters = "abcdefgh"
        self.fingerprint = "fake"

    @property
    def dimension(self) -> int:
        return len(self.letters)

    def embed_many(self, texts):
        for text in texts:
            if self.fail_on and self.fail_on in text:
                raise YaaaalragError("model failure")
        self.embedded.extend(texts)
        return [[float(text.lower().count(letter)) for letter in self.letters] for text in texts]


@pytest.fixture
def semantic_project(project, monkeypatch):
    """A project using a pretrained-style embedder. Returns the project and its model."""
    model = FakeModel()
    for module in ("yaaaalrag.ingest", "yaaaalrag.setup", "yaaaalrag.reset"):
        monkeypatch.setattr(f"{module}.create_embedder", lambda config: model)
    monkeypatch.setattr("yaaaalrag.search.load_embedder", lambda config: model)
    project.configure(embedding="model = sbert")
    reset(project.config, recreate=True)
    return project, model
