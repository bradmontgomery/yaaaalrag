"""Extract text from genuine files of every optional format."""

import zipfile

import pytest

from yaaaalrag.extractors import ExtractionError, extract_text
from yaaaalrag.scan import scan


def make_html(path):
    path.write_text("<html><style>p{}</style><script>evil()</script><p>Hello</p><p>walrus</p></html>")


def make_docx(path):
    import docx

    document = docx.Document()
    document.add_paragraph("Hello")
    document.add_paragraph("walrus")
    document.save(str(path))


def make_xlsx(path):
    import openpyxl

    workbook = openpyxl.Workbook()
    workbook.active.append(["Hello", None, "walrus"])
    workbook.save(path)


def make_pptx(path):
    from pptx import Presentation

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Hello"
    slide.placeholders[1].text = "walrus"
    presentation.save(str(path))


def make_odt(path):
    from odf.opendocument import OpenDocumentText
    from odf.text import P

    document = OpenDocumentText()
    document.text.addElement(P(text="Hello"))
    document.text.addElement(P(text="walrus"))
    document.save(str(path))


def make_ods(path):
    from odf.opendocument import OpenDocumentSpreadsheet
    from odf.table import Table, TableCell, TableRow
    from odf.text import P

    document = OpenDocumentSpreadsheet()
    table, row = Table(name="Data"), TableRow()
    for value in ("Hello", "walrus"):
        cell = TableCell()
        cell.addElement(P(text=value))
        row.addElement(cell)
    table.addElement(row)
    document.spreadsheet.addElement(table)
    document.save(str(path))


MAKERS = {
    ".html": make_html,
    ".docx": make_docx,
    ".xlsx": make_xlsx,
    ".pptx": make_pptx,
    ".odt": make_odt,
    ".ods": make_ods,
}


@pytest.mark.parametrize("extension", MAKERS)
def test_text_is_extracted(tmp_path, extension):
    path = tmp_path / f"file{extension}"
    MAKERS[extension](path)
    text = extract_text(path)
    assert "Hello" in text
    assert "walrus" in text
    assert "evil" not in text


@pytest.mark.parametrize("extension", [*MAKERS, ".pdf", ".odp", ".md"])
def test_damaged_files_are_reported_not_fatal(project, extension):
    path = project.notes / f"broken{extension}"
    path.write_bytes(b"\xff\xfe\x80 not a real file")
    with pytest.raises(ExtractionError):
        extract_text(path)
    project.configure(ingestion=f"directories =\n    {project.notes}\nextensions = {extension}")
    assert scan(project.config).unreadable == {str(path)}


def test_xlsx_entity_expansion_is_blocked(tmp_path):
    """A 'billion laughs' workbook must be refused, not expanded into gigabytes of text."""
    good, bomb = tmp_path / "good.xlsx", tmp_path / "bomb.xlsx"
    make_xlsx(good)
    levels = "".join(f'<!ENTITY l{i} "{f"&l{i - 1};" * 10}">' for i in range(1, 10))
    sheet = (
        f'<!DOCTYPE worksheet [<!ENTITY l0 "lol">{levels}]>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1">'
        '<c r="A1" t="inlineStr"><is><t>&l9;</t></is></c></row></sheetData></worksheet>'
    )
    with zipfile.ZipFile(good) as source, zipfile.ZipFile(bomb, "w") as target:
        for name in source.namelist():
            target.writestr(name, sheet if name == "xl/worksheets/sheet1.xml" else source.read(name))
    with pytest.raises(ExtractionError, match="invalid XML"):
        extract_text(bomb)
