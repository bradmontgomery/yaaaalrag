"""Hybrid retrieval: query parsing, and fusion of dense and lexical result sets."""

import re

from yaaaalrag.backends.base import SearchHit

MAX_QUERY_TERMS = 64


def query_terms(query: str) -> list[str]:
    """Split a query into unique lowercase words, safe to quote in a full-text query.

    Punctuation only separates words, so input like "covid-19" or "what's" can't be read as
    search operators by SQLite FTS5 or PostgreSQL.
    """
    return list(dict.fromkeys(re.findall(r"\w+", query.lower())))[:MAX_QUERY_TERMS]


def reciprocal_rank_fusion(
    dense_results: list[SearchHit],
    lexical_results: list[SearchHit],
    k: int = 60,
    limit: int = 5,
) -> list[SearchHit]:
    """Fuse dense (vector) and lexical (BM25) search results via RRF.

    Each result list is a ranked list of (file_path, content, score) tuples,
    already ordered best-first. RRF re-ranks by summing 1 / (k + rank) across
    the lists a result appears in, ignoring the original scores (which live
    in incomparable spaces — cosine similarity vs. BM25/ts_rank).

    Args:
        dense_results: Ranked results from vector similarity search
        lexical_results: Ranked results from lexical/full-text search
        k: RRF constant (higher = flatter influence of rank position)
        limit: Maximum number of fused results to return

    Returns:
        List of (file_path, content, fused_score) tuples, best first.
        A result present in only one list is still included.
    """
    scores: dict[tuple[str, str], float] = {}

    for results in (dense_results, lexical_results):
        for rank, (file_path, content, _score) in enumerate(results, start=1):
            key = (file_path, content)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [SearchHit(file_path, content, score) for (file_path, content), score in ranked[:limit]]
