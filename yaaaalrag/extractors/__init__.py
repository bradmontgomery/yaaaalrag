"""Extractors module for pluggable file text extraction.

Provides a registry of file extractors that convert various document
formats into plain text suitable for embedding.
"""

import logging
from pathlib import Path

from yaaaalrag.extractors.base import ExtractionError, Extractor
from yaaaalrag.extractors.html import HtmlExtractor
from yaaaalrag.extractors.odf import OdpExtractor, OdsExtractor, OdtExtractor
from yaaaalrag.extractors.office import DocxExtractor, PptxExtractor, XlsxExtractor
from yaaaalrag.extractors.pdf import PdfExtractor
from yaaaalrag.extractors.text import TextExtractor

logger = logging.getLogger(__name__)

# All known extractor classes
_EXTRACTOR_CLASSES: list[type[Extractor]] = [
    TextExtractor,
    HtmlExtractor,
    PdfExtractor,
    DocxExtractor,
    XlsxExtractor,
    PptxExtractor,
    OdtExtractor,
    OdsExtractor,
    OdpExtractor,
]

# Build registry: extension -> extractor instance
_EXTRACTOR_REGISTRY: dict[str, Extractor] = {}
for _cls in _EXTRACTOR_CLASSES:
    _instance = _cls()
    for _ext in _instance.supported_extensions:
        _EXTRACTOR_REGISTRY[_ext] = _instance


def get_extractor(extension: str) -> Extractor | None:
    """Get an extractor for a given file extension.

    Args:
        extension: File extension including the dot (e.g., '.pdf')

    Returns:
        Extractor instance or None if no extractor is registered
    """
    return _EXTRACTOR_REGISTRY.get(extension.lower())


def supported_extensions() -> set[str]:
    """Get the set of all supported file extensions.

    Returns:
        Set of file extensions (e.g., {'.md', '.txt', '.pdf', ...})
    """
    return set(_EXTRACTOR_REGISTRY.keys())


def extract_text(file_path: Path) -> str:
    """Extract text from a file using the appropriate extractor.

    Convenience function that looks up the extractor by file extension
    and extracts text.

    Args:
        file_path: Path to the file

    Returns:
        Extracted plain text

    Raises:
        ExtractionError: If no extractor is found or extraction fails
    """
    ext = file_path.suffix.lower()
    extractor = get_extractor(ext)
    if extractor is None:
        raise ExtractionError(file_path, f"No extractor registered for extension '{ext}'")
    return extractor.extract(file_path)


__all__ = [
    "DocxExtractor",
    "ExtractionError",
    "Extractor",
    "HtmlExtractor",
    "OdpExtractor",
    "OdsExtractor",
    "OdtExtractor",
    "PdfExtractor",
    "PptxExtractor",
    "TextExtractor",
    "XlsxExtractor",
    "extract_text",
    "get_extractor",
    "supported_extensions",
]
