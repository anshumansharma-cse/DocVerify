
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PyPdfError


class DocumentExtractionError(Exception):
    """Base error raised when document text cannot be extracted."""


class UnsupportedDocumentFormatError(DocumentExtractionError, ValueError):
    """Raised when a file extension is not supported for text extraction."""


class EncryptedDocumentError(DocumentExtractionError):
    """Raised when a document is password-protected or encrypted."""


class UnreadableDocumentError(DocumentExtractionError):
    """Raised when a document is corrupt or cannot be parsed."""


def _extract_pdf_text(path: Path) -> str:
    """Extract text from all pages of a PDF file."""
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise EncryptedDocumentError(
                        "PDF is encrypted and requires a password."
                    )
            except EncryptedDocumentError:
                raise
            except (PyPdfError, NotImplementedError) as exc:
                raise EncryptedDocumentError(
                    "PDF is encrypted and could not be decrypted."
                ) from exc

        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages_text).strip()
    except EncryptedDocumentError:
        raise
    except FileNotDecryptedError as exc:
        raise EncryptedDocumentError(
            "PDF is encrypted and cannot be read."
        ) from exc
    except (PyPdfError, OSError, ValueError) as exc:
        raise UnreadableDocumentError(
            f"Could not read PDF document: {exc}"
        ) from exc


def _collect_table_text(tables) -> list[str]:
    """Extract non-empty cell text from docx tables, avoiding duplicate merged cells."""
    lines: list[str] = []
    for table in tables:
        for row in table.rows:
            seen_cells: set[int] = set()
            row_cells: list[str] = []
            for cell in row.cells:
                cell_id = id(cell._tc)
                if cell_id in seen_cells:
                    continue
                seen_cells.add(cell_id)
                cell_text = " ".join(
                    part.strip() for part in cell.text.splitlines() if part.strip()
                )
                if cell_text:
                    row_cells.append(cell_text)
            if row_cells:
                lines.append(" | ".join(row_cells))
    return lines


def _extract_docx_text(path: Path) -> str:
    """Extract text from paragraphs, tables, headers, and footers of a DOCX file."""
    try:
        document = Document(str(path))
    except (PackageNotFoundError, BadZipFile, OSError, ValueError, KeyError) as exc:
        raise UnreadableDocumentError(
            f"Could not read DOCX document: {exc}"
        ) from exc

    parts: list[str] = []

    for section in document.sections:
        for container in (section.header, section.footer):
            for paragraph in container.paragraphs:
                if paragraph.text.strip():
                    parts.append(paragraph.text.strip())
            parts.extend(_collect_table_text(container.tables))

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    parts.extend(_collect_table_text(document.tables))

    return "\n".join(parts).strip()


def extract_text(file_path: str) -> str:
    """
    Extract text from text-based PDF or DOCX documents.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise UnreadableDocumentError(f"Not a valid file: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return _extract_pdf_text(path)
    if extension == ".docx":
        return _extract_docx_text(path)

    raise UnsupportedDocumentFormatError(
        f"Unsupported document format: {extension or '(none)'}"
    )
