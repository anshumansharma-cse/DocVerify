"""Format dispatch for PDF, DOCX, and image text extraction."""

import logging
import re
from pathlib import Path

from PIL import Image

from services.extraction_types import ExtractionResult, PageExtraction
from services.ocr import (
    OCRProcessingError,
    OCRResult,
    OCRTimeoutError,
    OCRUnavailableError,
    UnreadableImageError,
    ocr_image,
    ocr_image_file,
    retry_sparse_ocr,
)
from services.text_extractor import (
    EncryptedDocumentError,
    UnreadableDocumentError,
    _extract_docx_text,
    extract_pdf_pages,
)
from settings import OCR_MIN_CONFIDENCE, PDF_RENDER_SCALE

logger = logging.getLogger(__name__)
MIN_EXTRACTED_CHARS = 20
MIN_MEANINGFUL_CHARACTERS = 10
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _meaningful_text(text: str) -> bool:
    return (
        len(text.strip()) >= MIN_EXTRACTED_CHARS
        and len(re.findall(r"[A-Za-z0-9]", text)) >= MIN_MEANINGFUL_CHARACTERS
    )


def _build_result(
    path: Path,
    *,
    source_format: str,
    method: str,
    status: str,
    text: str = "",
    page_count: int | None = None,
    pages: list[PageExtraction] | None = None,
    ocr_used: bool = False,
    ocr_confidence: float | None = None,
    warnings: list[str] | None = None,
    error: str | None = None,
) -> ExtractionResult:
    cleaned = text.strip()
    characters = len(cleaned)
    readable = status == "ok" and _meaningful_text(cleaned)
    return {
        "filename": path.name,
        "extension": path.suffix.casefold(),
        "source_format": source_format,
        "method": method,
        "status": status,
        "success": status in {"ok", "partial", "low_confidence"},
        "readable": readable,
        "text": cleaned,
        "characters": characters,
        "word_count": len(cleaned.split()) if cleaned else 0,
        "empty": characters == 0,
        "page_count": page_count,
        "pages": pages or [],
        "ocr_used": ocr_used,
        "ocr_confidence": ocr_confidence,
        "warnings": warnings or [],
        "error": error,
    }


def _ocr_failure_status(exc: Exception) -> str:
    if isinstance(exc, OCRUnavailableError):
        return "ocr_unavailable"
    if isinstance(exc, OCRTimeoutError):
        return "ocr_timeout"
    if isinstance(exc, UnreadableImageError):
        return "unreadable"
    if isinstance(exc, OCRProcessingError):
        return "ocr_failed"
    return "ocr_failed"


def _render_pdf_page(path: Path, page_number: int) -> Image.Image:
    """Render a PDF page on CPU using the bundled PDFium library."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise OCRUnavailableError("PDF page rendering support is unavailable.") from exc

    document = None
    page = None
    bitmap = None
    try:
        document = pdfium.PdfDocument(str(path))
        page = document[page_number]
        bitmap = page.render(scale=PDF_RENDER_SCALE)
        return bitmap.to_pil().convert("RGB")
    except (OSError, RuntimeError, ValueError) as exc:
        logger.info("PDF page rendering failed for %s page %s: %s", path.name, page_number + 1, exc)
        raise OCRProcessingError("PDF page could not be rendered for OCR.") from exc
    finally:
        if bitmap is not None:
            bitmap.close()
        if page is not None:
            page.close()
        if document is not None:
            document.close()


def _confidence(word_confidences: list[float]) -> float | None:
    if not word_confidences:
        return None
    return round(sum(word_confidences) / len(word_confidences), 2)


def _extract_pdf(path: Path) -> ExtractionResult:
    pages = extract_pdf_pages(path)
    page_diagnostics: list[PageExtraction] = []
    page_texts: list[str] = []
    warnings: list[str] = []
    confidence_values: list[float] = []
    ocr_used = False
    low_confidence = False
    failed_ocr_status: str | None = None
    partial_page_failure = False

    for index, (text, contains_images) in enumerate(pages):
        page_text = text.strip()
        method = "pdf_text"
        page_status = "ok" if page_text else "empty"
        page_confidence: float | None = None
        warning: str | None = None

        if not _meaningful_text(page_text) and contains_images:
            ocr_used = True
            method = "ocr"
            try:
                image = _render_pdf_page(path, index)
                result: OCRResult = ocr_image(image)
                result = retry_sparse_ocr(image, result)
                page_text = result.text.strip()
                page_confidence = result.confidence
                confidence_values.extend(result.word_confidences)
                if not page_text:
                    page_status = "no_text"
                    warning = f"OCR found no readable text on page {index + 1}."
                    partial_page_failure = True
                elif page_confidence is None or page_confidence < OCR_MIN_CONFIDENCE:
                    page_status = "low_confidence"
                    warning = f"OCR confidence is low on page {index + 1}; manual review required."
                    low_confidence = True
                else:
                    page_status = "ok"
            except (OCRUnavailableError, OCRTimeoutError, OCRProcessingError) as exc:
                page_status = _ocr_failure_status(exc)
                warning = f"OCR could not read page {index + 1}: {exc}"
                failed_ocr_status = failed_ocr_status or page_status
                partial_page_failure = True

        if warning:
            warnings.append(warning)
        page_texts.append(page_text)
        page_diagnostics.append({
            "page_number": index + 1,
            "method": method,
            "characters": len(page_text),
            "confidence": page_confidence,
            "status": page_status,
            "warning": warning,
        })

    text = "\n".join(page_texts).strip()
    confidence = _confidence(confidence_values)
    if not _meaningful_text(text):
        if failed_ocr_status:
            status = failed_ocr_status
            error = warnings[0] if warnings else "OCR did not produce readable text."
        else:
            status = "empty_or_scanned"
            error = "PDF contains little or no readable text (possibly blank or scanned)."
    elif low_confidence:
        status = "low_confidence"
        error = "OCR confidence is low; manual review is required."
    elif partial_page_failure:
        status = "partial"
        error = "One or more image-based PDF pages could not be read reliably."
    else:
        status = "ok"
        error = None

    method = "pdf_text_ocr" if ocr_used else "pdf_text"
    return _build_result(
        path,
        source_format="pdf",
        method=method,
        status=status,
        text=text,
        page_count=len(pages),
        pages=page_diagnostics,
        ocr_used=ocr_used,
        ocr_confidence=confidence,
        warnings=warnings,
        error=error,
    )


def _extract_image(path: Path) -> ExtractionResult:
    try:
        result = ocr_image_file(path)
    except (OCRUnavailableError, OCRTimeoutError, OCRProcessingError, UnreadableImageError) as exc:
        status = _ocr_failure_status(exc)
        return _build_result(
            path,
            source_format=path.suffix.lstrip(".").casefold(),
            method="ocr",
            status=status,
            ocr_used=True,
            warnings=[str(exc)],
            error=str(exc),
        )

    confidence = result.confidence
    if not _meaningful_text(result.text):
        status = "empty_or_scanned"
        warning = "OCR found little or no readable text in the image."
    elif confidence is None or confidence < OCR_MIN_CONFIDENCE:
        status = "low_confidence"
        warning = "OCR confidence is low or unavailable; manual review is required."
    else:
        status = "ok"
        warning = None

    page: PageExtraction = {
        "page_number": 1,
        "method": "ocr",
        "characters": len(result.text.strip()),
        "confidence": confidence,
        "status": status,
        "warning": warning,
    }
    return _build_result(
        path,
        source_format=path.suffix.lstrip(".").casefold(),
        method="ocr",
        status=status,
        text=result.text,
        page_count=1,
        pages=[page],
        ocr_used=True,
        ocr_confidence=confidence,
        warnings=[warning] if warning else [],
        error=warning,
    )


def extract_document(file_path: str | Path) -> ExtractionResult:
    """Extract text from a supported document format into one common result."""
    path = Path(file_path)
    extension = path.suffix.casefold()
    source_format = extension.lstrip(".")

    if not path.exists() or not path.is_file():
        return _build_result(
            path,
            source_format=source_format or "unknown",
            method="none",
            status="missing",
            error="File not found or is not a regular file.",
        )

    if extension not in {".pdf", ".docx", *IMAGE_EXTENSIONS}:
        return _build_result(
            path,
            source_format=source_format or "unknown",
            method="none",
            status="unsupported_format",
            error=f"Unsupported document format: {extension or '(none)'}",
        )

    try:
        if extension == ".pdf":
            return _extract_pdf(path)
        if extension == ".docx":
            text = _extract_docx_text(path)
            status = "ok" if _meaningful_text(text) else "empty_or_scanned"
            error = None if status == "ok" else "DOCX contains little or no readable text."
            return _build_result(
                path,
                source_format="docx",
                method="docx_text",
                status=status,
                text=text,
                error=error,
            )
        return _extract_image(path)
    except EncryptedDocumentError:
        return _build_result(
            path,
            source_format=source_format,
            method="pdf_text",
            status="encrypted",
            error="PDF is encrypted and cannot be read without a password.",
        )
    except UnreadableDocumentError:
        return _build_result(
            path,
            source_format=source_format,
            method="pdf_text" if extension == ".pdf" else "docx_text",
            status="unreadable",
            error=f"Could not read the {source_format.upper()} document.",
        )
    except Exception:
        logger.exception("Unexpected extraction failure for %s", path.name)
        return _build_result(
            path,
            source_format=source_format,
            method="none",
            status="extraction_failed",
            error="Document extraction failed unexpectedly.",
        )
