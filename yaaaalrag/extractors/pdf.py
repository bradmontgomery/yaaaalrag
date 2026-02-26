"""PDF file extractor using pdfplumber."""

from pathlib import Path

from yaaaalrag.extractors.base import ExtractionError

try:
    import pdfplumber

    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


class PdfExtractor:
    """Extracts text from PDF files (.pdf).

    Uses pdfplumber for text extraction.
    Requires the pdfplumber package: pip install yaaaalrag[pdf]
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".pdf"]

    def extract(self, file_path: Path) -> str:
        """Extract text from a PDF file.

        Args:
            file_path: Path to the PDF file

        Returns:
            Plain text extracted from all pages

        Raises:
            ExtractionError: If extraction fails or pdfplumber is not installed
        """
        if not HAS_PDFPLUMBER:
            raise ExtractionError(
                file_path,
                "pdfplumber is required for PDF extraction. Install it with: pip install yaaaalrag[pdf]",
            )
        try:
            pages = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text)
            return "\n\n".join(pages)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e
