"""HTML file extractor using BeautifulSoup."""

from pathlib import Path

from yaaaalrag.extractors.base import ExtractionError

try:
    from bs4 import BeautifulSoup

    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


class HtmlExtractor:
    """Extracts text from HTML files (.html, .htm).

    Strips all HTML tags and returns plain text content.
    Requires the beautifulsoup4 package: pip install yaaaalrag[html]
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".html", ".htm"]

    def extract(self, file_path: Path) -> str:
        """Extract text from an HTML file.

        Args:
            file_path: Path to the HTML file

        Returns:
            Plain text extracted from HTML

        Raises:
            ExtractionError: If extraction fails or beautifulsoup4 is not installed
        """
        if not HAS_BS4:
            raise ExtractionError(
                file_path,
                "beautifulsoup4 is required for HTML extraction. Install it with: pip install yaaaalrag[html]",
            )
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for element in soup(["script", "style"]):
                element.decompose()

            text = soup.get_text(separator="\n")

            # Collapse excessive whitespace while preserving paragraph breaks
            lines = [line.strip() for line in text.splitlines()]
            return "\n".join(line for line in lines if line)
        except ExtractionError:
            raise
        except UnicodeDecodeError as e:
            raise ExtractionError(
                file_path,
                "Failed to decode HTML file with UTF-8 encoding",
            ) from e
        except PermissionError as e:
            raise ExtractionError(
                file_path,
                "Permission denied when reading HTML file",
            ) from e
        except OSError as e:
            raise ExtractionError(
                file_path,
                "OS error while reading HTML file",
            ) from e
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e
