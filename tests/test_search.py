"""Tests for the shared search path."""

import pytest

from yaaaalrag.backends import SearchHit
from yaaaalrag.errors import IndexNotReadyError, YaaaalragError
from yaaaalrag.search import Searcher, SearchResults, format_results


# Bug 4: a running server used to keep the old vocabulary after a re-ingest
def test_open_searcher_notices_a_reingest(project):
    project.ingest()
    searcher = Searcher(project.config)
    searcher.search("sourdough")
    project.write("animals.md", "aardvark badger capybara dingo elephant")
    project.ingest()

    assert searcher.search("capybara").hits[0].file_path.endswith("animals.md")
    assert searcher._embedder.fingerprint != ""


def test_embedder_is_loaded_once(project, monkeypatch):
    import yaaaalrag.search as module

    project.ingest()
    loads = []
    real_load = module.load_embedder
    monkeypatch.setattr(module, "load_embedder", lambda config: loads.append(1) or real_load(config))
    searcher = Searcher(project.config)
    for _ in range(3):
        searcher.search("sourdough")
    assert len(loads) == 1


# Bug 6: a query with no known words used to return arbitrary notes
@pytest.mark.parametrize("hybrid", ["true", "false"])
def test_unknown_words_match_nothing(project, hybrid):
    project.configure(retrieval=f"hybrid_search = {hybrid}")
    project.ingest()
    assert project.search("xylophone") == []


def test_score_label_depends_on_the_search_type(project):
    project.ingest()
    assert Searcher(project.config).search("sourdough").score_label == "Score"
    project.configure(retrieval="hybrid_search = false")
    results = Searcher(project.config).search("sourdough starter")
    assert results.score_label == "Similarity"
    assert 0 < results.hits[0].score <= 1


def test_limit_is_respected(project):
    for i in range(10):
        project.write(f"bread{i}.md", f"sourdough number{i}")
    project.ingest()
    assert len(project.search("sourdough", 3)) == 3


# Bug 9: out-of-range limits used to reach the database
@pytest.mark.parametrize("limit", [0, -1, 51, 5000])
def test_out_of_range_limits_are_rejected(project, limit):
    with pytest.raises(YaaaalragError, match="limit must be"):
        project.search("bread", limit)


def test_blank_query_is_rejected(project):
    with pytest.raises(YaaaalragError, match="empty"):
        project.search("  ")


def test_searching_before_ingesting_explains_what_to_do(project):
    with pytest.raises(IndexNotReadyError, match="yaaaalrag ingest"):
        project.search("bread")


def test_format_results():
    hits = [SearchHit("/a.md", "x" * 501, 0.12345), SearchHit("/b.md", "y" * 500, 0.1)]
    first, second = format_results(SearchResults(hits, "Score")).split("\n\n")
    assert first == f"File: /a.md\nScore: 0.123\n{'x' * 500}..."
    assert second == f"File: /b.md\nScore: 0.100\n{'y' * 500}"
    assert format_results(SearchResults([], "Score")) == "No results found"
