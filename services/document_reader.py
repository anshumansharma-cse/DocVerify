
from pathlib import Path

from services.text_extractor import (
    EncryptedDocumentError,
    UnreadableDocumentError,
    UnsupportedDocumentFormatError,
    extract_text,
)

MIN_EXTRACTED_CHARS = 20


def _build_result(
    path: Path,
    status: str,
    text: str = "",
    error: str | None = None,
) -> dict:
    """Build a consistent structured document-reading result."""
    stripped = text.strip()
    characters = len(stripped)
    return {
        "filename": path.name,
        "extension": path.suffix.casefold(),
        "status": status,
        "readable": status == "ok",
        "text": stripped,
        "characters": characters,
        "word_count": len(stripped.split()) if stripped else 0,
        "empty": characters == 0,
        "error": error,
    }


def read_document(
    file_path: str,
    min_text_chars: int = MIN_EXTRACTED_CHARS,
) -> dict:
    """
    Safely read a document and return extracted text, metadata, and structured status.

    Extraction failures and empty/scanned files are returned as structured statuses
    rather than raising exceptions so downstream validation can route them cleanly.
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return _build_result(
            path,
            status="missing",
            error=f"File not found or not a regular file: {path.name}",
        )

    try:
        text = extract_text(str(path))
    except UnsupportedDocumentFormatError as exc:
        return _build_result(
            path,
            status="unsupported_format",
            error=(
                f"{exc}. Content extraction in this stage supports "
                "text-based .pdf and .docx files only."
            ),
        )
    except EncryptedDocumentError as exc:
        return _build_result(
            path,
            status="encrypted",
            error=str(exc),
        )
    except (UnreadableDocumentError, OSError) as exc:
        return _build_result(
            path,
            status="unreadable",
            error=str(exc),
        )

    if len(text.strip()) < min_text_chars:
        return _build_result(
            path,
            status="empty_or_scanned",
            text=text,
            error=(
                "Document contains little or no extractable text "
                "(possibly empty or a scanned image-based PDF)."
            ),
        )

    return _build_result(path, status="ok", text=text)
