"""Base protocol for text extractors."""

from pathlib import Path
from typing import Protocol


class Extractor(Protocol):
    """Protocol for file text extractors.

    All extractor implementations must follow this interface.
    Extractors convert files of specific formats into plain text
    suitable for embedding.
    """

    @property
    def supported_extensions(self) -> list[str]:
        """File extensions supported by this extractor (e.g., ['.md', '.txt']).

        Extensions should include the leading dot and be lowercase.
        """
        ...

    def extract(self, file_path: Path) -> str:
        """Extract plain text from a file.

        Args:
            file_path: Path to the file to extract text from

        Returns:
            Extracted plain text content

        Raises:
            ExtractionError: If text extraction fails
        """
        ...


class ExtractionError(Exception):
    """Raised when text extraction from a file fails."""

    def __init__(self, file_path: Path, reason: str):
        self.file_path = file_path
        self.reason = reason
        super().__init__(f"Failed to extract text from {file_path}: {reason}")
