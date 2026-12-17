from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter

from services.document_reader import read_document
from services.text_extractor import (
    EncryptedDocumentError,
    UnreadableDocumentError,
    UnsupportedDocumentFormatError,
    extract_text,
)


def _build_text_pdf(path: Path, text: str) -> Path:
    """Create a minimal single-page PDF containing extractable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
        (
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 "
            b"/BaseFont /Helvetica >>\nendobj\n"
        ),
    ]

    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_start = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        body.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("latin-1")
    )
    path.write_bytes(bytes(body))
    return path


def test_read_text_pdf_success(tmp_path):
    pdf_path = _build_text_pdf(
        tmp_path / "sample_resume.pdf",
        "Anshuman Sharma Software Engineer Experience Education Skills",
    )

    result = read_document(str(pdf_path))

    assert result["status"] == "ok"
    assert result["readable"] is True
    assert result["empty"] is False
    assert result["error"] is None
    assert "Anshuman Sharma" in result["text"]
    assert result["characters"] >= 20


def test_read_blank_or_scanned_pdf_returns_empty_or_scanned(tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    result = read_document(str(pdf_path))

    assert result["status"] == "empty_or_scanned"
    assert result["readable"] is False
    assert result["empty"] is True
    assert "scanned" in result["error"].lower()


def test_read_encrypted_pdf_returns_encrypted(tmp_path):
    pdf_path = tmp_path / "protected.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret123")
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(EncryptedDocumentError):
        extract_text(str(pdf_path))

    result = read_document(str(pdf_path))

    assert result["status"] == "encrypted"
    assert result["readable"] is False
    assert "encrypted" in result["error"].lower()


def test_read_corrupt_pdf_returns_unreadable(tmp_path):
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"not a valid pdf file at all")

    with pytest.raises(UnreadableDocumentError):
        extract_text(str(pdf_path))

    result = read_document(str(pdf_path))

    assert result["status"] == "unreadable"
    assert result["readable"] is False
    assert result["error"] is not None


def test_read_docx_paragraphs_tables_headers_and_footers(tmp_path):
    docx_path = tmp_path / "transcript.docx"
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "University Academic Header"
    doc.sections[0].footer.paragraphs[0].text = "Official Registrar Footer"
    doc.add_paragraph("Student Name: Anshuman Sharma")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Course"
    table.cell(0, 1).text = "Grade"
    table.cell(1, 0).text = "Algorithms"
    table.cell(1, 1).text = "A+"
    doc.save(str(docx_path))

    result = read_document(str(docx_path))

    assert result["status"] == "ok"
    assert result["readable"] is True
    assert "University Academic Header" in result["text"]
    assert "Official Registrar Footer" in result["text"]
    assert "Student Name: Anshuman Sharma" in result["text"]
    assert "Algorithms | A+" in result["text"]


def test_read_empty_docx_returns_empty_or_scanned(tmp_path):
    docx_path = tmp_path / "empty.docx"
    Document().save(str(docx_path))

    result = read_document(str(docx_path))

    assert result["status"] == "empty_or_scanned"
    assert result["readable"] is False
    assert result["empty"] is True


def test_read_corrupt_docx_returns_unreadable(tmp_path):
    docx_path = tmp_path / "corrupt.docx"
    docx_path.write_bytes(b"corrupt zip bytes")

    with pytest.raises(UnreadableDocumentError):
        extract_text(str(docx_path))

    result = read_document(str(docx_path))

    assert result["status"] == "unreadable"
    assert result["readable"] is False


@pytest.mark.parametrize("filename", ["legacy.doc"])
def test_read_unsupported_formats_return_unsupported_format(tmp_path, filename):
    file_path = tmp_path / filename
    file_path.write_bytes(b"dummy content")

    with pytest.raises(UnsupportedDocumentFormatError):
        extract_text(str(file_path))

    result = read_document(str(file_path))

    assert result["status"] == "unsupported_format"
    assert result["readable"] is False
    assert "not supported" in result["error"].lower() or "unsupported" in result["error"].lower()


@pytest.mark.parametrize("filename", ["photo.jpg", "scan.png"])
def test_corrupt_supported_images_return_unreadable(tmp_path, filename):
    file_path = tmp_path / filename
    file_path.write_bytes(b"dummy image bytes")

    result = read_document(str(file_path))

    assert result["status"] == "unreadable"
    assert result["readable"] is False
    assert result["error"] is not None


def test_read_missing_file_returns_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError):
        extract_text(str(missing_path))

    result = read_document(str(missing_path))

    assert result["status"] == "missing"
    assert result["readable"] is False
    assert result["error"] is not None
