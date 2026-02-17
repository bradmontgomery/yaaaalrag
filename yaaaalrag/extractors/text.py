"""Text-based file extractors for plain text and markdown files."""

from pathlib import Path

from yaaaalrag.extractors.base import ExtractionError


class TextExtractor:
    """Extracts text from plain text files (.txt, .md).

    These files are read directly as UTF-8 text with no transformation.
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".md", ".txt"]

    def extract(self, file_path: Path) -> str:
        """Extract text from a plain text file.

        Args:
            file_path: Path to the text file

        Returns:
            File content as a string

        Raises:
            ExtractionError: If the file cannot be read
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError as e:
            raise ExtractionError(file_path, f"Encoding error: {e}") from e
        except PermissionError as e:
            raise ExtractionError(file_path, f"Permission denied: {e}") from e
        except OSError as e:
            raise ExtractionError(file_path, f"OS error: {e}") from e
