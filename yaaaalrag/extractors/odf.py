"""OpenDocument format extractors (.odt, .ods, .odp)."""

from pathlib import Path
from typing import Any

from yaaaalrag.extractors.base import ExtractionError

try:
    from odf.draw import Page
    from odf.opendocument import load as odf_load
    from odf.table import Table, TableCell, TableRow
    from odf.text import P

    HAS_ODF = True
except ImportError:
    HAS_ODF = False


def _odf_missing_error(file_path: Path) -> ExtractionError:
    """Create an ExtractionError for missing odfpy dependency."""
    return ExtractionError(
        file_path,
        "odfpy is required for OpenDocument extraction. Install the 'odf' extra: yaaaalrag[odf]",
    )


def _get_text_from_element(element: Any) -> str:
    """Recursively extract text content from an ODF element."""
    texts = []
    if hasattr(element, "childNodes"):
        for child in element.childNodes:
            if hasattr(child, "data"):
                texts.append(child.data)
            else:
                texts.append(_get_text_from_element(child))
    return "".join(texts)


class OdtExtractor:
    """Extracts text from OpenDocument Text files (.odt).

    Requires the odfpy package, from the 'odf' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".odt"]

    def extract(self, file_path: Path) -> str:
        """Extract text from an .odt file.

        Args:
            file_path: Path to the .odt file

        Returns:
            Plain text extracted from the document

        Raises:
            ExtractionError: If extraction fails or odfpy is not installed
        """
        if not HAS_ODF:
            raise _odf_missing_error(file_path)
        try:
            doc = odf_load(str(file_path))
            paragraphs = doc.getElementsByType(P)
            texts = []
            for p in paragraphs:
                text = _get_text_from_element(p).strip()
                if text:
                    texts.append(text)
            return "\n\n".join(texts)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e


class OdsExtractor:
    """Extracts text from OpenDocument Spreadsheet files (.ods).

    Requires the odfpy package, from the 'odf' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".ods"]

    def extract(self, file_path: Path) -> str:
        """Extract text from an .ods file.

        Args:
            file_path: Path to the .ods file

        Returns:
            Plain text extracted from all sheets and cells

        Raises:
            ExtractionError: If extraction fails or odfpy is not installed
        """
        if not HAS_ODF:
            raise _odf_missing_error(file_path)
        try:
            doc = odf_load(str(file_path))
            tables = doc.getElementsByType(Table)
            sheets = []
            for table in tables:
                table_name = table.getAttribute("name") or "Unnamed"
                rows_text = []
                for row in table.getElementsByType(TableRow):
                    cells = []
                    for cell in row.getElementsByType(TableCell):
                        cell_text = _get_text_from_element(cell).strip()
                        if cell_text:
                            cells.append(cell_text)
                    if cells:
                        rows_text.append("\t".join(cells))
                if rows_text:
                    sheets.append(f"[Sheet: {table_name}]\n" + "\n".join(rows_text))
            return "\n\n".join(sheets)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e


class OdpExtractor:
    """Extracts text from OpenDocument Presentation files (.odp).

    Requires the odfpy package, from the 'odf' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".odp"]

    def extract(self, file_path: Path) -> str:
        """Extract text from an .odp file.

        Args:
            file_path: Path to the .odp file

        Returns:
            Plain text extracted from all slides

        Raises:
            ExtractionError: If extraction fails or odfpy is not installed
        """
        if not HAS_ODF:
            raise _odf_missing_error(file_path)
        try:
            doc = odf_load(str(file_path))
            pages = doc.getElementsByType(Page)
            slides = []
            for i, page in enumerate(pages, 1):
                texts = []
                for p in page.getElementsByType(P):
                    text = _get_text_from_element(p).strip()
                    if text:
                        texts.append(text)
                if texts:
                    slides.append(f"[Slide {i}]\n" + "\n".join(texts))
            return "\n\n".join(slides)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e
