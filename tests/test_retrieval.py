"""Tests for hybrid retrieval (Reciprocal Rank Fusion)."""

from yaaaalrag.retrieval import MAX_QUERY_TERMS, query_terms, reciprocal_rank_fusion


def test_empty_inputs_return_empty():
    assert reciprocal_rank_fusion([], [], limit=5) == []


def test_dense_only_results_are_ranked_by_dense_order():
    dense = [("a.md", "content a", 0.9), ("b.md", "content b", 0.8)]
    fused = reciprocal_rank_fusion(dense, [], limit=5)
    assert [f[0] for f in fused] == ["a.md", "b.md"]


def test_lexical_only_results_are_ranked_by_lexical_order():
    lexical = [("a.md", "content a", 5.0), ("b.md", "content b", 2.0)]
    fused = reciprocal_rank_fusion([], lexical, limit=5)
    assert [f[0] for f in fused] == ["a.md", "b.md"]


def test_result_in_both_lists_ranks_above_single_list_result():
    dense = [("a.md", "content a", 0.9), ("b.md", "content b", 0.5)]
    lexical = [("c.md", "content c", 5.0), ("a.md", "content a", 3.0)]
    fused = reciprocal_rank_fusion(dense, lexical, limit=5)
    # "a.md" appears (rank 1 in both), should outrank single-appearance results
    assert fused[0][0] == "a.md"


def test_limit_truncates_results():
    dense = [(f"{i}.md", f"content {i}", 1.0 - i * 0.01) for i in range(10)]
    fused = reciprocal_rank_fusion(dense, [], limit=3)
    assert len(fused) == 3


def test_k_constant_flattens_rank_influence():
    dense = [("a.md", "content a", 0.9), ("b.md", "content b", 0.1)]
    fused_small_k = reciprocal_rank_fusion(dense, [], k=1, limit=5)
    fused_large_k = reciprocal_rank_fusion(dense, [], k=1000, limit=5)
    # Order is preserved either way (dense-only), but scores compress with larger k
    small_gap = fused_small_k[0][2] - fused_small_k[1][2]
    large_gap = fused_large_k[0][2] - fused_large_k[1][2]
    assert large_gap < small_gap


def test_duplicate_file_different_chunks_treated_independently():
    # Same file_path, different chunk content — must not collapse into one entry
    dense = [("a.md", "chunk 1", 0.9), ("a.md", "chunk 2", 0.8)]
    fused = reciprocal_rank_fusion(dense, [], limit=5)
    assert len(fused) == 2
    contents = {f[1] for f in fused}
    assert contents == {"chunk 1", "chunk 2"}


def test_original_scores_are_not_reused_in_fused_output():
    dense = [("a.md", "content a", 999.0)]
    fused = reciprocal_rank_fusion(dense, [], k=60, limit=5)
    # Fused score is 1/(60+1), not the original dense score
    assert fused[0][2] != 999.0
    assert abs(fused[0][2] - (1.0 / 61)) < 1e-9


def test_query_terms_are_unique_words_without_punctuation():
    assert query_terms("What's COVID-19? covid!") == ["what", "s", "covid", "19"]
    assert query_terms("caf\u00e9 \u65e5\u672c") == ["caf\u00e9", "\u65e5\u672c"]
    assert query_terms("?!") == []
    assert len(query_terms(" ".join(map(str, range(1000))))) == MAX_QUERY_TERMS
