"""Compatibility wrapper around the common document extraction interface."""

from services.document_extraction import extract_document
from services.extraction_types import ExtractionResult

MIN_EXTRACTED_CHARS = 20


def read_document(
    file_path: str,
    min_text_chars: int = MIN_EXTRACTED_CHARS,
) -> ExtractionResult:
    """Return extraction text, status, methods, confidence, and page diagnostics."""
    result = extract_document(file_path)
    if result["status"] == "ok" and result["characters"] < min_text_chars:
        result["status"] = "empty_or_scanned"
        result["success"] = False
        result["readable"] = False
        result["error"] = "Document contains little or no readable text."
    return result
