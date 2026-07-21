"""Document chunking for ingestion.

Chunk size and overlap are measured in characters, not tokens, to avoid
adding a tokenizer dependency. As a rough guide, ~1000 characters
approximates the ~256-token input limit of `all-MiniLM-L6-v2`.
"""

import re

_HEADING_RE = re.compile(r"(?=^#{1,6}\s)", re.MULTILINE)


def _split_paragraphs(text: str) -> list[str]:
    """Split text into heading-delimited sections, then paragraphs within each."""
    sections = _HEADING_RE.split(text) if _HEADING_RE.search(text) else [text]
    paragraphs = []
    for section in sections:
        for para in re.split(r"\n\s*\n", section):
            para = para.strip("\n")
            if para.strip():
                paragraphs.append(para)
    return paragraphs


def _split_oversized(paragraph: str, chunk_size: int) -> list[str]:
    """Fall back to raw character slicing for a paragraph longer than chunk_size."""
    return [paragraph[i : i + chunk_size] for i in range(0, len(paragraph), chunk_size)]


def chunk_text(content: str, chunk_size: int, chunk_overlap: int = 0) -> list[str]:
    """Split content into overlapping chunks for embedding.

    Splits on markdown headings first, then paragraph (blank-line) boundaries,
    packing paragraphs into chunks up to chunk_size characters. A single
    paragraph longer than chunk_size is sliced directly. chunk_overlap
    characters of trailing context are carried into the start of the next
    chunk for continuity.

    Args:
        content: Full text content to chunk
        chunk_size: Maximum chunk size in characters. <= 0 disables chunking
            and returns the content as a single chunk.
        chunk_overlap: Number of trailing characters carried into the next chunk

    Returns:
        List of text chunks. Empty input yields an empty list.
    """
    if not content or not content.strip():
        return []

    if chunk_size <= 0:
        return [content]

    overlap = min(chunk_overlap, chunk_size - 1) if chunk_overlap > 0 else 0

    pieces: list[str] = []
    for paragraph in _split_paragraphs(content):
        if len(paragraph) > chunk_size:
            pieces.extend(_split_oversized(paragraph, chunk_size))
        else:
            pieces.append(paragraph)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{piece}" if tail else piece
            # A single overlap+piece combo can still exceed chunk_size if the
            # piece itself is large; that's fine, it becomes its own chunk.
            if len(current) > chunk_size and len(piece) <= chunk_size:
                current = piece
        else:
            current = piece

    if current:
        chunks.append(current)

    return chunks if chunks else [content[:chunk_size]]
