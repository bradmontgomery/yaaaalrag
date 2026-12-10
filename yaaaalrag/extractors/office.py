"""Microsoft Office file extractors (.docx, .xlsx, .pptx)."""

from pathlib import Path

from yaaaalrag.extractors.base import ExtractionError

# Optional imports with graceful degradation
try:
    import docx

    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import openpyxl

    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    from pptx import Presentation

    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False


class DocxExtractor:
    """Extracts text from Microsoft Word documents (.docx).

    Extracts paragraph text from .docx files.
    Requires the python-docx package, from the 'docx' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".docx"]

    def extract(self, file_path: Path) -> str:
        """Extract text from a .docx file.

        Args:
            file_path: Path to the .docx file

        Returns:
            Plain text extracted from all paragraphs

        Raises:
            ExtractionError: If extraction fails or python-docx is not installed
        """
        if not HAS_DOCX:
            raise ExtractionError(
                file_path,
                "python-docx is required for .docx extraction. Install the 'docx' extra: yaaaalrag[docx]",
            )
        try:
            doc = docx.Document(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e


class XlsxExtractor:
    """Extracts text from Microsoft Excel spreadsheets (.xlsx).

    Reads cell values from all sheets.
    Requires the openpyxl package, from the 'xlsx' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".xlsx"]

    def extract(self, file_path: Path) -> str:
        """Extract text from a .xlsx file.

        Args:
            file_path: Path to the .xlsx file

        Returns:
            Plain text extracted from all sheets and cells

        Raises:
            ExtractionError: If extraction fails or openpyxl is not installed
        """
        if not HAS_OPENPYXL:
            raise ExtractionError(
                file_path,
                "openpyxl is required for .xlsx extraction. Install the 'xlsx' extra: yaaaalrag[xlsx]",
            )
        try:
            with file_path.open("rb") as f:
                wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
                sheets = []
                for sheet_name in wb.sheetnames:
                    ws = wb[sheet_name]
                    rows = []
                    for row in ws.iter_rows(values_only=True):
                        cell_values = [str(cell) for cell in row if cell is not None]
                        if cell_values:
                            rows.append("\t".join(cell_values))
                    if rows:
                        sheets.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows))
            return "\n\n".join(sheets)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e


class PptxExtractor:
    """Extracts text from Microsoft PowerPoint presentations (.pptx).

    Reads text from all slides and text frames.
    Requires the python-pptx package, from the 'pptx' extra
    """

    @property
    def supported_extensions(self) -> list[str]:
        """Supported file extensions."""
        return [".pptx"]

    def extract(self, file_path: Path) -> str:
        """Extract text from a .pptx file.

        Args:
            file_path: Path to the .pptx file

        Returns:
            Plain text extracted from all slides

        Raises:
            ExtractionError: If extraction fails or python-pptx is not installed
        """
        if not HAS_PPTX:
            raise ExtractionError(
                file_path,
                "python-pptx is required for .pptx extraction. Install the 'pptx' extra: yaaaalrag[pptx]",
            )
        try:
            prs = Presentation(str(file_path))
            slides = []
            for i, slide in enumerate(prs.slides, 1):
                texts = []
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for paragraph in shape.text_frame.paragraphs:
                            text = paragraph.text.strip()
                            if text:
                                texts.append(text)
                if texts:
                    slides.append(f"[Slide {i}]\n" + "\n".join(texts))
            return "\n\n".join(slides)
        except ExtractionError:
            raise
        except Exception as e:
            raise ExtractionError(file_path, str(e)) from e
