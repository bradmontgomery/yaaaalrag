"""Tests for the extractors package."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from yaaaalrag.extractors import (
    ExtractionError,
    extract_text,
    get_extractor,
    supported_extensions,
)
from yaaaalrag.extractors.base import ExtractionError as BaseExtractionError
from yaaaalrag.extractors.text import TextExtractor

# ---------------------------------------------------------------------------
# Registry / __init__ tests
# ---------------------------------------------------------------------------


class TestRegistry:
    """Tests for the extractor registry and convenience functions."""

    def test_supported_extensions_includes_text(self):
        exts = supported_extensions()
        assert ".md" in exts
        assert ".txt" in exts

    def test_supported_extensions_includes_all_formats(self):
        exts = supported_extensions()
        expected = {".md", ".txt", ".html", ".htm", ".pdf", ".docx", ".xlsx", ".pptx", ".odt", ".ods", ".odp"}
        assert expected == exts

    def test_get_extractor_known(self):
        ext = get_extractor(".md")
        assert ext is not None
        assert ".md" in ext.supported_extensions

    def test_get_extractor_unknown(self):
        assert get_extractor(".xyz") is None

    def test_get_extractor_case_insensitive(self):
        assert get_extractor(".MD") is not None
        assert get_extractor(".Pdf") is not None

    def test_extract_text_unknown_extension(self, tmp_path):
        f = tmp_path / "file.xyz"
        f.write_text("hello")
        with pytest.raises(ExtractionError, match="No extractor registered"):
            extract_text(f)


# ---------------------------------------------------------------------------
# ExtractionError tests
# ---------------------------------------------------------------------------


class TestExtractionError:
    """Tests for ExtractionError."""

    def test_attributes(self):
        err = BaseExtractionError(Path("/tmp/x.pdf"), "corrupt file")
        assert err.file_path == Path("/tmp/x.pdf")
        assert err.reason == "corrupt file"
        assert "corrupt file" in str(err)
        assert "/tmp/x.pdf" in str(err)


# ---------------------------------------------------------------------------
# TextExtractor tests
# ---------------------------------------------------------------------------


class TestTextExtractor:
    """Tests for TextExtractor (.md, .txt)."""

    def test_supported_extensions(self):
        ext = TextExtractor()
        assert ".md" in ext.supported_extensions
        assert ".txt" in ext.supported_extensions

    def test_extract_md(self, tmp_path):
        f = tmp_path / "notes.md"
        f.write_text("# Hello\n\nSome markdown content.", encoding="utf-8")
        result = TextExtractor().extract(f)
        assert "# Hello" in result
        assert "Some markdown content." in result

    def test_extract_txt(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("Plain text content here.", encoding="utf-8")
        result = TextExtractor().extract(f)
        assert result == "Plain text content here."

    def test_extract_unicode(self, tmp_path):
        f = tmp_path / "unicode.txt"
        f.write_text("Hello, world! Cafe\u0301 \u2603", encoding="utf-8")
        result = TextExtractor().extract(f)
        assert "\u2603" in result

    def test_extract_encoding_error(self, tmp_path):
        f = tmp_path / "binary.txt"
        f.write_bytes(b"\x80\x81\x82\x83")
        with pytest.raises(ExtractionError, match="Encoding error"):
            TextExtractor().extract(f)

    def test_extract_permission_error(self, tmp_path):
        f = tmp_path / "noperm.txt"
        f.write_text("secret")
        f.chmod(0o000)
        try:
            with pytest.raises(ExtractionError, match="Permission denied"):
                TextExtractor().extract(f)
        finally:
            f.chmod(0o644)

    def test_extract_nonexistent(self, tmp_path):
        f = tmp_path / "nope.txt"
        with pytest.raises(ExtractionError, match="OS error"):
            TextExtractor().extract(f)


# ---------------------------------------------------------------------------
# HtmlExtractor tests
# ---------------------------------------------------------------------------


class TestHtmlExtractor:
    """Tests for HtmlExtractor (.html, .htm)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.html import HtmlExtractor

        ext = HtmlExtractor()
        assert ".html" in ext.supported_extensions
        assert ".htm" in ext.supported_extensions

    def test_extract_simple_html(self, tmp_path):
        from yaaaalrag.extractors.html import HtmlExtractor

        f = tmp_path / "page.html"
        f.write_text("<html><body><h1>Title</h1><p>Content here</p></body></html>", encoding="utf-8")
        result = HtmlExtractor().extract(f)
        assert "Title" in result
        assert "Content here" in result
        # Tags should be stripped
        assert "<h1>" not in result
        assert "<p>" not in result

    def test_extract_strips_script_and_style(self, tmp_path):
        from yaaaalrag.extractors.html import HtmlExtractor

        f = tmp_path / "page.html"
        f.write_text(
            "<html><head><style>body{color:red}</style></head>"
            "<body><script>alert('hi')</script><p>Real content</p></body></html>",
            encoding="utf-8",
        )
        result = HtmlExtractor().extract(f)
        assert "Real content" in result
        assert "alert" not in result
        assert "color:red" not in result

    def test_extract_collapses_whitespace(self, tmp_path):
        from yaaaalrag.extractors.html import HtmlExtractor

        f = tmp_path / "page.html"
        f.write_text("<p>  Line one  </p>\n\n\n<p>  Line two  </p>", encoding="utf-8")
        result = HtmlExtractor().extract(f)
        assert "Line one" in result
        assert "Line two" in result
        # Should not have blank lines
        assert "\n\n" not in result

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.html import HtmlExtractor

        f = tmp_path / "page.html"
        f.write_text("<p>Hello</p>", encoding="utf-8")
        with patch("yaaaalrag.extractors.html.HAS_BS4", False):
            with pytest.raises(ExtractionError, match="beautifulsoup4 is required"):
                HtmlExtractor().extract(f)


# ---------------------------------------------------------------------------
# PdfExtractor tests
# ---------------------------------------------------------------------------


class TestPdfExtractor:
    """Tests for PdfExtractor (.pdf)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.pdf import PdfExtractor

        ext = PdfExtractor()
        assert ext.supported_extensions == [".pdf"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.pdf import PdfExtractor

        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4 fake")
        with patch("yaaaalrag.extractors.pdf.HAS_PDFPLUMBER", False):
            with pytest.raises(ExtractionError, match="pdfplumber is required"):
                PdfExtractor().extract(f)

    def test_extract_pdf(self, tmp_path):
        from yaaaalrag.extractors.pdf import PdfExtractor

        f = tmp_path / "doc.pdf"
        f.write_bytes(b"fake pdf")

        # Mock pdfplumber
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Page 1 text"
        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)

        with patch("yaaaalrag.extractors.pdf.HAS_PDFPLUMBER", True):
            with patch("yaaaalrag.extractors.pdf.pdfplumber") as mock_pdfplumber:
                mock_pdfplumber.open.return_value = mock_pdf
                result = PdfExtractor().extract(f)
                assert result == "Page 1 text"

    def test_extract_pdf_multiple_pages(self, tmp_path):
        from yaaaalrag.extractors.pdf import PdfExtractor

        f = tmp_path / "doc.pdf"
        f.write_bytes(b"fake pdf")

        page1 = MagicMock()
        page1.extract_text.return_value = "First page"
        page2 = MagicMock()
        page2.extract_text.return_value = None  # Empty page
        page3 = MagicMock()
        page3.extract_text.return_value = "Third page"

        mock_pdf = MagicMock()
        mock_pdf.pages = [page1, page2, page3]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)

        with patch("yaaaalrag.extractors.pdf.HAS_PDFPLUMBER", True):
            with patch("yaaaalrag.extractors.pdf.pdfplumber") as mock_pdfplumber:
                mock_pdfplumber.open.return_value = mock_pdf
                result = PdfExtractor().extract(f)
                assert "First page" in result
                assert "Third page" in result

    def test_extract_pdf_error(self, tmp_path):
        from yaaaalrag.extractors.pdf import PdfExtractor

        f = tmp_path / "doc.pdf"
        f.write_bytes(b"fake pdf")

        with patch("yaaaalrag.extractors.pdf.HAS_PDFPLUMBER", True):
            with patch("yaaaalrag.extractors.pdf.pdfplumber") as mock_pdfplumber:
                mock_pdfplumber.open.side_effect = Exception("Corrupt PDF")
                with pytest.raises(ExtractionError, match="Corrupt PDF"):
                    PdfExtractor().extract(f)


# ---------------------------------------------------------------------------
# DocxExtractor tests
# ---------------------------------------------------------------------------


class TestDocxExtractor:
    """Tests for DocxExtractor (.docx)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.office import DocxExtractor

        assert DocxExtractor().supported_extensions == [".docx"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.office import DocxExtractor

        f = tmp_path / "doc.docx"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.office.HAS_DOCX", False):
            with pytest.raises(ExtractionError, match="python-docx is required"):
                DocxExtractor().extract(f)

    def test_extract_docx(self, tmp_path):
        from yaaaalrag.extractors.office import DocxExtractor

        f = tmp_path / "doc.docx"
        f.write_bytes(b"fake")

        mock_para1 = MagicMock()
        mock_para1.text = "First paragraph"
        mock_para2 = MagicMock()
        mock_para2.text = ""  # Empty paragraph
        mock_para3 = MagicMock()
        mock_para3.text = "Third paragraph"

        mock_doc = MagicMock()
        mock_doc.paragraphs = [mock_para1, mock_para2, mock_para3]

        with patch("yaaaalrag.extractors.office.HAS_DOCX", True):
            with patch("yaaaalrag.extractors.office.docx") as mock_docx:
                mock_docx.Document.return_value = mock_doc
                result = DocxExtractor().extract(f)
                assert "First paragraph" in result
                assert "Third paragraph" in result


# ---------------------------------------------------------------------------
# XlsxExtractor tests
# ---------------------------------------------------------------------------


class TestXlsxExtractor:
    """Tests for XlsxExtractor (.xlsx)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.office import XlsxExtractor

        assert XlsxExtractor().supported_extensions == [".xlsx"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.office import XlsxExtractor

        f = tmp_path / "sheet.xlsx"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.office.HAS_OPENPYXL", False):
            with pytest.raises(ExtractionError, match="openpyxl is required"):
                XlsxExtractor().extract(f)

    def test_extract_xlsx(self, tmp_path):
        from yaaaalrag.extractors.office import XlsxExtractor

        f = tmp_path / "sheet.xlsx"
        f.write_bytes(b"fake")

        mock_ws = MagicMock()
        mock_ws.iter_rows.return_value = [
            ("Name", "Age"),
            ("Alice", 30),
            (None, None),  # Empty row
        ]

        mock_wb = MagicMock()
        mock_wb.sheetnames = ["Sheet1"]
        mock_wb.__getitem__ = MagicMock(return_value=mock_ws)

        with patch("yaaaalrag.extractors.office.HAS_OPENPYXL", True):
            with patch("yaaaalrag.extractors.office.openpyxl") as mock_openpyxl:
                mock_openpyxl.load_workbook.return_value = mock_wb
                result = XlsxExtractor().extract(f)
                assert "[Sheet: Sheet1]" in result
                assert "Name" in result
                assert "Alice" in result


# ---------------------------------------------------------------------------
# PptxExtractor tests
# ---------------------------------------------------------------------------


class TestPptxExtractor:
    """Tests for PptxExtractor (.pptx)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.office import PptxExtractor

        assert PptxExtractor().supported_extensions == [".pptx"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.office import PptxExtractor

        f = tmp_path / "slides.pptx"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.office.HAS_PPTX", False):
            with pytest.raises(ExtractionError, match="python-pptx is required"):
                PptxExtractor().extract(f)

    def test_extract_pptx(self, tmp_path):
        from yaaaalrag.extractors.office import PptxExtractor

        f = tmp_path / "slides.pptx"
        f.write_bytes(b"fake")

        mock_para1 = MagicMock()
        mock_para1.text = "Slide title"
        mock_para2 = MagicMock()
        mock_para2.text = "Bullet point"
        mock_para3 = MagicMock()
        mock_para3.text = ""  # Empty

        mock_text_frame = MagicMock()
        mock_text_frame.paragraphs = [mock_para1, mock_para2, mock_para3]

        mock_shape = MagicMock()
        mock_shape.has_text_frame = True
        mock_shape.text_frame = mock_text_frame

        mock_slide = MagicMock()
        mock_slide.shapes = [mock_shape]

        mock_prs = MagicMock()
        mock_prs.slides = [mock_slide]

        with patch("yaaaalrag.extractors.office.HAS_PPTX", True):
            with patch("yaaaalrag.extractors.office.Presentation", return_value=mock_prs):
                result = PptxExtractor().extract(f)
                assert "[Slide 1]" in result
                assert "Slide title" in result
                assert "Bullet point" in result


# ---------------------------------------------------------------------------
# OdtExtractor tests
# ---------------------------------------------------------------------------


class TestOdtExtractor:
    """Tests for OdtExtractor (.odt)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.odf import OdtExtractor

        assert OdtExtractor().supported_extensions == [".odt"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.odf import OdtExtractor

        f = tmp_path / "doc.odt"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.odf.HAS_ODF", False):
            with pytest.raises(ExtractionError, match="odfpy is required"):
                OdtExtractor().extract(f)

    def test_extract_odt(self, tmp_path):
        from yaaaalrag.extractors.odf import OdtExtractor

        f = tmp_path / "doc.odt"
        f.write_bytes(b"fake")

        mock_text_node1 = MagicMock()
        mock_text_node1.data = "Hello"
        mock_text_node1.childNodes = []

        mock_p1 = MagicMock()
        mock_p1.childNodes = [mock_text_node1]

        mock_text_node2 = MagicMock()
        mock_text_node2.data = "World"
        mock_text_node2.childNodes = []

        mock_p2 = MagicMock()
        mock_p2.childNodes = [mock_text_node2]

        mock_doc = MagicMock()
        mock_doc.getElementsByType.return_value = [mock_p1, mock_p2]

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", return_value=mock_doc):
                result = OdtExtractor().extract(f)
                assert "Hello" in result
                assert "World" in result

    def test_extract_odt_error(self, tmp_path):
        from yaaaalrag.extractors.odf import OdtExtractor

        f = tmp_path / "bad.odt"
        f.write_bytes(b"fake")

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", side_effect=Exception("Corrupt ODT")):
                with pytest.raises(ExtractionError, match="Corrupt ODT"):
                    OdtExtractor().extract(f)


# ---------------------------------------------------------------------------
# OdsExtractor tests
# ---------------------------------------------------------------------------


class TestOdsExtractor:
    """Tests for OdsExtractor (.ods)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.odf import OdsExtractor

        assert OdsExtractor().supported_extensions == [".ods"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.odf import OdsExtractor

        f = tmp_path / "sheet.ods"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.odf.HAS_ODF", False):
            with pytest.raises(ExtractionError, match="odfpy is required"):
                OdsExtractor().extract(f)

    def test_extract_ods(self, tmp_path):
        from yaaaalrag.extractors.odf import OdsExtractor

        f = tmp_path / "sheet.ods"
        f.write_bytes(b"fake")

        # Build mock cell nodes
        mock_cell_text1 = MagicMock()
        mock_cell_text1.data = "Name"
        mock_cell_text1.childNodes = []

        mock_cell1 = MagicMock()
        mock_cell1.childNodes = [mock_cell_text1]

        mock_cell_text2 = MagicMock()
        mock_cell_text2.data = "Age"
        mock_cell_text2.childNodes = []

        mock_cell2 = MagicMock()
        mock_cell2.childNodes = [mock_cell_text2]

        mock_row = MagicMock()

        mock_table = MagicMock()
        mock_table.getAttribute.return_value = "Data"

        mock_doc = MagicMock()

        # Mock getElementsByType to return different things based on the type arg
        from yaaaalrag.extractors.odf import Table, TableCell, TableRow

        def mock_get_elements(type_cls):
            if type_cls is Table:
                return [mock_table]
            if type_cls is TableRow:
                return [mock_row]
            if type_cls is TableCell:
                return [mock_cell1, mock_cell2]
            return []

        mock_doc.getElementsByType.side_effect = mock_get_elements
        mock_table.getElementsByType.side_effect = mock_get_elements
        mock_row.getElementsByType.side_effect = mock_get_elements

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", return_value=mock_doc):
                result = OdsExtractor().extract(f)
                assert "[Sheet: Data]" in result
                assert "Name" in result
                assert "Age" in result

    def test_extract_ods_error(self, tmp_path):
        from yaaaalrag.extractors.odf import OdsExtractor

        f = tmp_path / "bad.ods"
        f.write_bytes(b"fake")

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", side_effect=Exception("Corrupt ODS")):
                with pytest.raises(ExtractionError, match="Corrupt ODS"):
                    OdsExtractor().extract(f)


# ---------------------------------------------------------------------------
# OdpExtractor tests
# ---------------------------------------------------------------------------


class TestOdpExtractor:
    """Tests for OdpExtractor (.odp)."""

    def test_supported_extensions(self):
        from yaaaalrag.extractors.odf import OdpExtractor

        assert OdpExtractor().supported_extensions == [".odp"]

    def test_extract_missing_dependency(self, tmp_path):
        from yaaaalrag.extractors.odf import OdpExtractor

        f = tmp_path / "slides.odp"
        f.write_bytes(b"fake")
        with patch("yaaaalrag.extractors.odf.HAS_ODF", False):
            with pytest.raises(ExtractionError, match="odfpy is required"):
                OdpExtractor().extract(f)

    def test_extract_odp(self, tmp_path):
        from yaaaalrag.extractors.odf import OdpExtractor

        f = tmp_path / "slides.odp"
        f.write_bytes(b"fake")

        # Build mock paragraph nodes
        mock_text_node = MagicMock()
        mock_text_node.data = "Slide content"
        mock_text_node.childNodes = []

        mock_p = MagicMock()
        mock_p.childNodes = [mock_text_node]

        mock_page = MagicMock()

        mock_doc = MagicMock()

        from yaaaalrag.extractors.odf import P, Page

        def mock_get_elements(type_cls):
            if type_cls is Page:
                return [mock_page]
            if type_cls is P:
                return [mock_p]
            return []

        mock_doc.getElementsByType.side_effect = mock_get_elements
        mock_page.getElementsByType.side_effect = mock_get_elements

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", return_value=mock_doc):
                result = OdpExtractor().extract(f)
                assert "[Slide 1]" in result
                assert "Slide content" in result

    def test_extract_odp_error(self, tmp_path):
        from yaaaalrag.extractors.odf import OdpExtractor

        f = tmp_path / "bad.odp"
        f.write_bytes(b"fake")

        with patch("yaaaalrag.extractors.odf.HAS_ODF", True):
            with patch("yaaaalrag.extractors.odf.odf_load", side_effect=Exception("Corrupt ODP")):
                with pytest.raises(ExtractionError, match="Corrupt ODP"):
                    OdpExtractor().extract(f)


# ---------------------------------------------------------------------------
# Integration: extract_text convenience function
# ---------------------------------------------------------------------------


class TestExtractTextIntegration:
    """Tests for the extract_text convenience function."""

    def test_extract_md_file(self, tmp_path):
        f = tmp_path / "readme.md"
        f.write_text("# README\n\nContent here.", encoding="utf-8")
        result = extract_text(f)
        assert "# README" in result

    def test_extract_txt_file(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("Some plain text.", encoding="utf-8")
        result = extract_text(f)
        assert result == "Some plain text."

    def test_extract_unsupported_extension(self, tmp_path):
        f = tmp_path / "file.zzz"
        f.write_text("data")
        with pytest.raises(ExtractionError, match="No extractor registered"):
            extract_text(f)
