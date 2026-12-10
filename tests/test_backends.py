"""Behaviour every backend must share, checked against real databases.

SQLite always runs. PostgreSQL runs when YAAAALRAG_TEST_PG_DSN is set (CI does this).
"""

import sqlite3
import sys
from types import SimpleNamespace

import pytest

from yaaaalrag.backends import Chunk, get_backend
from yaaaalrag.backends.sqlite import SQLiteBackend
from yaaaalrag.errors import IndexNotReadyError, MissingDependencyError
from yaaaalrag.index_info import SCHEMA_VERSION, IndexInfo

INFO = IndexInfo(SCHEMA_VERSION, 3, embedder="tfidf", model="tfidf", fingerprint="f1")
CATS = [
    Chunk("/n/cats.md", "all about cats", "h1", [1.0, 0.0, 0.0], '{"chunk_index": 0}'),
    Chunk("/n/cats.md", "more on kittens", "h1", [0.9, 0.1, 0.0], '{"chunk_index": 1}'),
]
DOGS = [Chunk("/n/dogs.md", "all about dogs", "h2", [0.0, 1.0, 0.0], "{}")]


def make_config(tmp_path, backend="sqlite", **overrides):
    settings = {
        "backend_type": backend,
        "sqlite_path": tmp_path / "index.db",
        "vector_quantization": "none",
        "vector_index": "none",
        "db_connection": "",
    }
    return SimpleNamespace(**{**settings, **overrides})


@pytest.fixture(params=["sqlite", "postgresql"])
def config(request, tmp_path):
    dsn = request.getfixturevalue("pg_dsn") if request.param == "postgresql" else ""
    return make_config(tmp_path, request.param, db_connection=dsn)


@pytest.fixture
def empty_backend(config):
    """A backend whose database has no tables."""
    backend = get_backend(config)
    conn = backend.connect()
    backend.drop_all(conn)
    yield backend
    backend.drop_all(conn)
    backend.close(conn)


@pytest.fixture
def backend(empty_backend):
    empty_backend.setup_database(3)
    return empty_backend


@pytest.fixture
def conn(empty_backend):
    connection = empty_backend.connect()
    yield connection
    empty_backend.close(connection)


def texts(hits):
    return [hit.content for hit in hits]


def test_new_index_records_its_shape_but_no_embedder(backend, conn):
    info = backend.get_index_info(conn)
    assert (info.schema_version, info.dimension, info.quantization) == (SCHEMA_VERSION, 3, "none")
    assert (info.embedder, info.model, info.fingerprint, info.updated_at) == (None, None, None, None)
    assert backend.get_existing_hashes(conn) == {}


def test_setup_twice_keeps_data(backend, conn):
    backend.apply_changes(conn, INFO, chunks=DOGS)
    backend.setup_database(3)
    assert backend.get_existing_hashes(conn) == {"/n/dogs.md": "h2"}


def test_apply_changes_stores_chunks_and_origin(backend, conn):
    assert backend.apply_changes(conn, INFO, chunks=CATS + DOGS) == 3

    assert backend.get_existing_hashes(conn) == {"/n/cats.md": "h1", "/n/dogs.md": "h2"}
    assert texts(backend.get_chunks(conn, "/n/cats.md")) == ["all about cats", "more on kittens"]
    info = backend.get_index_info(conn)
    assert (info.embedder, info.model, info.fingerprint) == ("tfidf", "tfidf", "f1")
    assert info.updated_at


def test_replacing_a_file_removes_all_its_old_chunks(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS + DOGS)
    new = Chunk("/n/cats.md", "now about lions", "h3", [0.0, 0.0, 1.0], "{}")

    backend.apply_changes(conn, INFO, delete_paths=["/n/cats.md"], chunks=[new])

    assert set(texts(backend.search(conn, [1.0, 1.0, 1.0], 10))) == {"all about dogs", "now about lions"}
    assert backend.search_lexical(conn, "cats", 5) == []
    assert texts(backend.search_lexical(conn, "lions", 5)) == ["now about lions"]


def test_replace_all(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS)
    backend.apply_changes(conn, INFO, chunks=DOGS, replace_all=True)
    assert texts(backend.search(conn, [1.0, 1.0, 0.0], 10)) == ["all about dogs"]
    assert backend.search_lexical(conn, "cats", 5) == []


def test_failure_midway_changes_nothing(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS)

    def interrupted():
        yield DOGS[0]
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        backend.apply_changes(conn, INFO, chunks=interrupted(), replace_all=True)

    assert backend.get_existing_hashes(conn) == {"/n/cats.md": "h1"}
    assert texts(backend.search(conn, [1.0, 0.0, 0.0], 5)) == ["all about cats", "more on kittens"]


def test_search_scores_are_cosine_similarity(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS + DOGS)
    hits = backend.search(conn, [5.0, 0.0, 0.0], 3)
    assert texts(hits) == ["all about cats", "more on kittens", "all about dogs"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.9939, 0.0], abs=1e-3)
    assert len(backend.search(conn, [1.0, 0.0, 0.0], 1)) == 1


def test_zero_vectors_are_searchable_by_keyword_only(backend, conn):
    blank = Chunk("/n/blank.md", "unusual words", "h4", [0.0, 0.0, 0.0], "{}")
    backend.apply_changes(conn, INFO, chunks=[*DOGS, blank])

    assert texts(backend.search(conn, [0.0, 1.0, 0.0], 5)) == ["all about dogs"]
    assert backend.search(conn, [0.0, 0.0, 0.0], 5) == []
    assert texts(backend.search_lexical(conn, "unusual", 5)) == ["unusual words"]


@pytest.mark.parametrize(
    "query",
    ["covid-19", "what's covid?", 'say "covid', "covid AND", "(covid", "covid:*", "covid missingword", "or covid"],
)
def test_lexical_search_accepts_any_punctuation_and_partial_matches(backend, conn, query):
    note = Chunk("/n/covid.md", "my covid-19 notes", "h5", [1.0, 0.0, 0.0], "{}")
    backend.apply_changes(conn, INFO, chunks=[*DOGS, note])
    assert texts(backend.search_lexical(conn, query, 5)) == ["my covid-19 notes"]


def test_lexical_search_ranks_better_matches_first_and_handles_no_words(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS + DOGS)
    assert texts(backend.search_lexical(conn, "kittens dogs", 1)) in (["more on kittens"], ["all about dogs"])
    assert backend.search_lexical(conn, "?!", 5) == []
    assert backend.search_lexical(conn, "giraffe", 5) == []


def test_truncate_clears_rows_and_origin(backend, conn):
    backend.apply_changes(conn, INFO, chunks=CATS)
    backend.truncate_documents(conn)
    assert backend.get_existing_hashes(conn) == {}
    assert backend.search_lexical(conn, "cats", 5) == []
    assert backend.get_index_info(conn).fingerprint is None


def test_drop_all_allows_a_new_dimension(backend, conn):
    backend.drop_all(conn)
    backend.setup_database(2)
    backend.apply_changes(conn, INFO, chunks=[Chunk("/n/a.md", "text", "h", [1.0, 0.0], "{}")])
    assert texts(backend.search(conn, [1.0, 0.0], 1)) == ["text"]


def test_missing_and_outdated_indexes_are_distinguished(empty_backend, conn):
    with pytest.raises(IndexNotReadyError, match="yaaaalrag setup"):
        empty_backend.get_index_info(conn)

    with conn:
        conn.cursor().execute("CREATE TABLE documents (id INTEGER, content_hash TEXT)")
    with pytest.raises(IndexNotReadyError, match="older version"):
        empty_backend.get_index_info(conn)
    with pytest.raises(IndexNotReadyError, match="older version"):
        empty_backend.setup_database(3)


@pytest.mark.parametrize("dimension", [0, -1, 20000, "3"])
def test_invalid_dimensions_are_rejected(empty_backend, dimension):
    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        empty_backend.setup_database(dimension)


def test_ivfflat_index_is_created_once_there_is_data(tmp_path, pg_dsn):
    backend = get_backend(make_config(tmp_path, "postgresql", db_connection=pg_dsn, vector_index="ivfflat"))
    conn = backend.connect()
    try:
        backend.drop_all(conn)
        for rows, expected in ((0, 0), (1, 1)):
            if rows:
                backend.apply_changes(conn, INFO, chunks=DOGS)
            backend.setup_database(3)
            with conn, conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM pg_indexes WHERE indexname = 'documents_embedding_idx'")
                assert cur.fetchone()[0] == expected
    finally:
        backend.drop_all(conn)
        backend.close(conn)


def test_missing_postgresql_database_is_created(tmp_path, pg_dsn):
    import psycopg2
    from psycopg2.extensions import make_dsn

    name = "yaaaalrag_test_created"
    admin = psycopg2.connect(pg_dsn)
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {name}")
            backend = get_backend(make_config(tmp_path, "postgresql", db_connection=make_dsn(pg_dsn, dbname=name)))
            backend.setup_database(3)
            conn = backend.connect()
            assert backend.get_index_info(conn).dimension == 3
            backend.close(conn)
            cur.execute(f"DROP DATABASE {name}")
    finally:
        admin.close()


@pytest.mark.parametrize(("quantization", "bytes_per_vector"), [("none", 64), ("int8", 16), ("binary", 2)])
def test_sqlite_quantization_shrinks_storage_and_still_ranks(tmp_path, quantization, bytes_per_vector):
    backend = SQLiteBackend(make_config(tmp_path, vector_quantization=quantization))
    near, far = [1.0] * 8 + [-1.0] * 8, [-1.0] * 8 + [1.0] * 8
    backend.setup_database(16)
    conn = backend.connect()
    chunks = [Chunk("/far", "far", "h", far, "{}"), Chunk("/near", "near", "h", near, "{}")]
    backend.apply_changes(conn, INFO, chunks=chunks)

    hits = backend.search(conn, near, 2)
    assert texts(hits) == ["near", "far"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert conn.execute("SELECT length(embedding) FROM vec_documents").fetchone()[0] == bytes_per_vector
    conn.close()


def test_sqlite_binary_accepts_dimensions_that_are_not_whole_bytes(tmp_path):
    backend = SQLiteBackend(make_config(tmp_path, vector_quantization="binary"))
    backend.setup_database(3)
    conn = backend.connect()
    backend.apply_changes(conn, INFO, chunks=DOGS)
    assert texts(backend.search(conn, [0.0, 1.0, 0.0], 1)) == ["all about dogs"]
    conn.close()


def test_sqlite_deletes_more_files_than_its_variable_limit(tmp_path):
    backend = SQLiteBackend(make_config(tmp_path))
    backend.setup_database(3)
    conn = backend.connect()
    paths = [f"/n/{i}.md" for i in range(33_000)]
    backend.apply_changes(conn, INFO, chunks=(Chunk(p, "x", "h", [1.0, 0.0, 0.0], "{}") for p in paths))
    backend.apply_changes(conn, INFO, delete_paths=paths)
    assert backend.get_existing_hashes(conn) == {}
    conn.close()


def test_sqlite_database_errors_are_not_mistaken_for_an_empty_index(tmp_path):
    (tmp_path / "index.db").write_bytes(b"this is not a database" * 100)
    backend = SQLiteBackend(make_config(tmp_path))
    conn = sqlite3.connect(tmp_path / "index.db")
    for read in (backend.get_existing_hashes, backend.get_index_info):
        with pytest.raises(sqlite3.DatabaseError):
            read(conn)
    conn.close()


def test_sqlite_without_fts5_still_works(tmp_path, monkeypatch, caplog):
    class NoFts(sqlite3.Connection):
        def execute(self, statement, *args):
            if "fts5" in statement:
                raise sqlite3.OperationalError("no such module: fts5")
            return super().execute(statement, *args)

    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda path: real_connect(path, factory=NoFts))
    backend = SQLiteBackend(make_config(tmp_path))
    backend.setup_database(3)
    conn = backend.connect()
    backend.apply_changes(conn, INFO, chunks=DOGS)
    assert backend.search_lexical(conn, "dogs", 5) == []
    assert "keyword search is disabled" in caplog.text
    conn.close()


def test_sqlite_without_extension_support_explains_the_fix(tmp_path, monkeypatch):
    class NoExtensions:
        def __init__(self, path):
            pass

        def close(self):
            pass

    monkeypatch.setattr(sqlite3, "connect", NoExtensions)
    with pytest.raises(MissingDependencyError, match="--managed-python"):
        SQLiteBackend(make_config(tmp_path)).connect()


def test_postgresql_without_its_driver_explains_the_fix(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    monkeypatch.delitem(sys.modules, "yaaaalrag.backends.postgresql", raising=False)
    with pytest.raises(MissingDependencyError, match=r"yaaaalrag\[postgresql\]"):
        get_backend(make_config(tmp_path, "postgresql"))
