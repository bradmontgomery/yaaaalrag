"""Tests for document chunking."""

from yaaaalrag.chunking import chunk_text


def test_chunk_text_empty_content_returns_empty_list():
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n  ", 100, 10) == []


def test_chunk_size_zero_disables_chunking():
    content = "line one\n\nline two\n\n" + ("word " * 500)
    assert chunk_text(content, 0, 0) == [content]


def test_chunk_size_negative_disables_chunking():
    content = "hello world"
    assert chunk_text(content, -5, 0) == [content]


def test_short_content_fits_in_single_chunk():
    content = "A short document that easily fits in one chunk."
    chunks = chunk_text(content, 1000, 100)
    assert chunks == [content]


def test_chunks_respect_max_size():
    content = "\n\n".join(f"Paragraph {i}. " + ("word " * 20) for i in range(30))
    chunks = chunk_text(content, 200, 20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 200


def test_all_content_preserved_across_chunks():
    words = [f"word{i}" for i in range(200)]
    # Separate paragraphs so packing (not raw character slicing) applies,
    # keeping word boundaries intact.
    content = "\n\n".join(words)
    chunks = chunk_text(content, 100, 0)
    rejoined = " ".join(chunks)
    for word in words:
        assert word in rejoined


def test_overlap_carries_trailing_context_into_next_chunk():
    content = "\n\n".join(f"Paragraph {i} " + ("x" * 40) for i in range(10))
    chunks = chunk_text(content, 150, 30)
    assert len(chunks) > 1
    # The tail of chunk N should reappear at the start of chunk N+1.
    tail = chunks[0][-30:]
    assert tail in chunks[1]


def test_oversized_paragraph_falls_back_to_character_slicing():
    huge_paragraph = "x" * 550
    chunks = chunk_text(huge_paragraph, 200, 0)
    assert len(chunks) == 3
    assert all(len(c) <= 200 for c in chunks)
    assert "".join(chunks) == huge_paragraph


def test_markdown_headings_influence_chunk_boundaries():
    content = "# Heading One\nIntro text.\n\n# Heading Two\nMore text."
    chunks = chunk_text(content, 25, 0)
    assert any("Heading One" in c for c in chunks)
    assert any("Heading Two" in c for c in chunks)


def test_overlap_larger_than_chunk_size_is_clamped():
    content = "\n\n".join(f"Paragraph {i} filler text here" for i in range(10))
    # Should not raise or infinite-loop even with a nonsensical overlap.
    chunks = chunk_text(content, 50, 10_000)
    assert len(chunks) > 0
    assert all(len(c) <= 10_000 for c in chunks)
