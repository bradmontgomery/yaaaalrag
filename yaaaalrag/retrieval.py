"""Hybrid retrieval: Reciprocal Rank Fusion of dense and lexical result sets."""


def reciprocal_rank_fusion(
    dense_results: list[tuple[str, str, float]],
    lexical_results: list[tuple[str, str, float]],
    k: int = 60,
    limit: int = 5,
) -> list[tuple[str, str, float]]:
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
    content_by_key: dict[tuple[str, str], tuple[str, str]] = {}

    for results in (dense_results, lexical_results):
        for rank, (file_path, content, _score) in enumerate(results, start=1):
            key = (file_path, content)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            content_by_key[key] = (file_path, content)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(file_path, content, score) for (file_path, content), score in ranked[:limit]]
