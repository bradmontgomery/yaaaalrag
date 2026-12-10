"""Behaviour every VectorDatabase backend must share, checked against real databases.

SQLite always runs. PostgreSQL runs when YAAAALRAG_TEST_PG_DSN is set (CI does this).
"""

from types import SimpleNamespace

import pytest

from yaaaalrag.backends import get_backend

IDENTITY = {"embedder": "tfidf", "model": "tfidf", "dimension": 3}
ROWS = [
    ("/n/cats.md", "all about cats", "h1", [1.0, 0.0, 0.0], '{"chunk_index": 0}'),
    ("/n/cats.md", "more on kittens", "h1", [0.9, 0.1, 0.0], '{"chunk_index": 1}'),
    ("/n/dogs.md", "all about dogs", "h2", [0.0, 1.0, 0.0], "{}"),
]


@pytest.fixture(params=["sqlite", "postgresql"])
def backend(request, tmp_path):
    config = SimpleNamespace(
        sqlite_path=tmp_path / "contract.db", vector_quantization="none", vector_index="none", db_connection=""
    )
    if request.param == "postgresql":
        config.db_connection = request.getfixturevalue("pg_dsn")
    instance = get_backend(request.param, config)
    instance.setup_database(3)
    yield instance
    conn = instance.connect()
    instance.drop_all(conn)
    instance.close(conn)


@pytest.fixture
def conn(backend):
    connection = backend.connect()
    yield connection
    backend.close(connection)


def test_hashes_are_reported_per_file(backend, conn):
    assert backend.get_existing_hashes(conn) == {}
    backend.insert_documents(conn, ROWS)
    assert backend.get_existing_hashes(conn) == {"/n/cats.md": "h1", "/n/dogs.md": "h2"}


def test_dense_search_ranks_by_similarity(backend, conn):
    backend.insert_documents(conn, ROWS)
    results = backend.search(conn, [1.0, 0.0, 0.0], 3)
    assert [r[1] for r in results] == ["all about cats", "more on kittens", "all about dogs"]
    assert results[0][2] > results[1][2] > results[2][2]
    assert len(backend.search(conn, [1.0, 0.0, 0.0], 1)) == 1


def test_lexical_search_finds_terms(backend, conn):
    backend.insert_documents(conn, ROWS)
    assert [r[0] for r in backend.search_lexical(conn, "dogs", 5)] == ["/n/dogs.md"]
    assert backend.search_lexical(conn, "giraffe", 5) == []


def test_delete_removes_every_chunk_everywhere(backend, conn):
    backend.insert_documents(conn, ROWS)
    backend.delete_documents(conn, ["/n/cats.md"])
    assert backend.get_existing_hashes(conn) == {"/n/dogs.md": "h2"}
    assert [r[0] for r in backend.search(conn, [1.0, 0.0, 0.0], 5)] == ["/n/dogs.md"]
    assert backend.search_lexical(conn, "cats", 5) == []


def test_identity_roundtrip_and_truncate(backend, conn):
    assert backend.get_embedder_info(conn) is None
    backend.set_embedder_info(conn, IDENTITY)
    assert backend.get_embedder_info(conn) == IDENTITY
    backend.insert_documents(conn, ROWS)

    backend.truncate_documents(conn)

    assert backend.get_existing_hashes(conn) == {}
    assert backend.get_embedder_info(conn) is None


def test_drop_all_allows_a_new_dimension(backend, conn):
    backend.drop_all(conn)
    backend.setup_database(2)
    backend.insert_documents(conn, [("/n/a.md", "text", "h", [1.0, 0.0], "{}")])
    assert backend.search(conn, [1.0, 0.0], 1)[0][0] == "/n/a.md"
