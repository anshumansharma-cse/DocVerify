# ocr testing
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter

from services import document_extraction
from services import ocr as ocr_module
from services.document_reader import read_document
from services.ocr import OCRResult


OCR_TEXT = (
    "Resume\nEmail candidate@example.com\n"
    "Work Experience\nEducation\nSkills"
)


def _image(path: Path, image_format: str) -> Path:
    image = Image.new("RGB", (900, 260), "white")
    ImageDraw.Draw(image).text(
        (35, 40),
        "Resume Work Experience Education Skills",
        fill="black",
        font=ImageFont.load_default(size=34),
    )
    image.save(path, format=image_format)
    return path


def _text_pdf(path: Path, text: str) -> Path:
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
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    body = bytearray(b"%PDF-1.4\n")
    offsets = []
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
    path.write_bytes(body)
    return path


def _scanned_pdf(path: Path) -> Path:
    scan = Image.new("RGB", (1000, 300), "white")
    ImageDraw.Draw(scan).text(
        (35, 45),
        "No Objection Certificate Head of Department",
        fill="black",
        font=ImageFont.load_default(size=34),
    )
    scan.save(path, format="PDF", resolution=150)
    return path


def _merge_pdf_pages(output: Path, *inputs: Path) -> Path:
    writer = PdfWriter()
    for source in inputs:
        writer.append(PdfReader(str(source)))
    with output.open("wb") as stream:
        writer.write(stream)
    return output


@pytest.mark.parametrize(
    ("extension", "image_format"),
    [(".png", "PNG"), (".jpg", "JPEG"), (".jpeg", "JPEG")],
)
def test_image_ocr_returns_confidence_and_format_diagnostics(
    tmp_path, monkeypatch, extension, image_format
):
    image_path = _image(tmp_path / f"resume{extension}", image_format)
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult(OCR_TEXT, 91.25, (90.0, 92.5)),
    )

    result = read_document(str(image_path))

    assert result["status"] == "ok"
    assert result["readable"] is True
    assert result["source_format"] == extension.lstrip(".")
    assert result["method"] == "ocr"
    assert result["ocr_used"] is True
    assert result["ocr_confidence"] == 91.25
    assert result["text"] == OCR_TEXT


def test_text_pdf_skips_ocr_when_page_text_is_sufficient(tmp_path, monkeypatch):
    pdf_path = _text_pdf(
        tmp_path / "resume.pdf",
        "Candidate Resume Work Experience Education Skills and qualifications",
    )
    monkeypatch.setattr(
        document_extraction,
        "ocr_image",
        lambda image: pytest.fail("OCR should not run for a readable text PDF"),
    )

    result = read_document(str(pdf_path))

    assert result["status"] == "ok"
    assert result["method"] == "pdf_text"
    assert result["ocr_used"] is False
    assert result["page_count"] == 1
    assert result["pages"][0]["method"] == "pdf_text"


def test_scanned_pdf_uses_ocr_and_preserves_page_diagnostics(tmp_path, monkeypatch):
    pdf_path = _scanned_pdf(tmp_path / "NOC.pdf")
    assert len(PdfReader(str(pdf_path)).pages[0].images) > 0
    monkeypatch.setattr(
        document_extraction,
        "ocr_image",
        lambda image: OCRResult(OCR_TEXT, 88.5, (87.0, 90.0)),
    )

    result = read_document(str(pdf_path))

    assert result["status"] == "ok"
    assert result["method"] == "pdf_text_ocr"
    assert result["ocr_used"] is True
    assert result["ocr_confidence"] == 88.5
    assert result["page_count"] == 1
    assert result["pages"][0]["method"] == "ocr"
    assert "No Objection" not in result["text"]
    assert "Resume" in result["text"]


def test_mixed_pdf_combines_text_and_ocr_pages_in_order(tmp_path, monkeypatch):
    text_page = _text_pdf(
        tmp_path / "page1.pdf",
        "Candidate Resume Work Experience Education Skills",
    )
    scan_page = _scanned_pdf(tmp_path / "page2.pdf")
    mixed = _merge_pdf_pages(tmp_path / "mixed.pdf", text_page, scan_page)
    monkeypatch.setattr(
        document_extraction,
        "ocr_image",
        lambda image: OCRResult("Scanned second page content", 86.0, (86.0,)),
    )

    result = read_document(str(mixed))

    assert result["status"] == "ok"
    assert result["page_count"] == 2
    assert result["pages"][0]["method"] == "pdf_text"
    assert result["pages"][1]["method"] == "ocr"
    assert result["text"].index("Candidate Resume") < result["text"].index(
        "Scanned second page"
    )


def test_empty_image_does_not_invent_confidence(tmp_path, monkeypatch):
    image_path = _image(tmp_path / "empty.png", "PNG")
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult("", None, ()),
    )
    monkeypatch.setattr(
        "services.ocr._run_ocr",
        lambda image, **kwargs: OCRResult("", None, ()),
    )

    result = read_document(str(image_path))

    assert result["status"] == "empty_or_scanned"
    assert result["ocr_used"] is True
    assert result["ocr_confidence"] is None
    assert result["error"]


def test_unreadable_image_is_a_safe_extraction_failure(tmp_path):
    image_path = tmp_path / "broken.jpg"
    image_path.write_bytes(b"\xff\xd8\xff invalid image data")

    result = read_document(str(image_path))

    assert result["status"] == "unreadable"
    assert "broken.jpg" not in result["error"]
    assert result["text"] == ""


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (document_extraction.OCRUnavailableError("missing"), "ocr_unavailable"),
        (document_extraction.OCRTimeoutError("timeout"), "ocr_timeout"),
        (document_extraction.OCRProcessingError("failed"), "ocr_failed"),
    ],
)
def test_image_ocr_engine_failures_are_reported(
    tmp_path, monkeypatch, error, status
):
    image_path = _image(tmp_path / "resume.png", "PNG")
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: (_ for _ in ()).throw(error),
    )

    result = read_document(str(image_path))

    assert result["status"] == status
    assert result["ocr_used"] is True
    assert result["readable"] is False
    assert result["error"]


def test_low_confidence_ocr_is_never_readable(tmp_path, monkeypatch):
    image_path = _image(tmp_path / "resume.png", "PNG")
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult(OCR_TEXT, 12.0, (12.0,)),
    )

    result = read_document(str(image_path))

    assert result["status"] == "low_confidence"
    assert result["success"] is True
    assert result["readable"] is False
    assert result["ocr_confidence"] == 12.0
    assert "manual review" in result["error"].lower()


def test_unexpected_extraction_exception_is_safe_and_explicit(tmp_path, monkeypatch):
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(
        document_extraction,
        "extract_pdf_pages",
        lambda path: (_ for _ in ()).throw(RuntimeError("internal detail")),
    )

    result = read_document(str(pdf_path))

    assert result["status"] == "extraction_failed"
    assert result["success"] is False
    assert "internal detail" not in result["error"]


def test_sparse_image_ocr_retries_with_native_resolution(
    tmp_path, monkeypatch
):
    image_path = Image.new("RGB", (400, 600), "white")
    path = tmp_path / "sparse-id.png"
    image_path.save(path)
    first_pass = OCRResult("Campus 201204", 58.0, (58.0,))
    alternate_pass = OCRResult(
        "SRM Faculty Engineering Programme Register No Student",
        55.0,
        (55.0,),
    )
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image: first_pass)
    calls = []

    def alternate_ocr(image, *, config=None, timeout=None):
        calls.append((image.size, config, timeout))
        return alternate_pass

    monkeypatch.setattr(ocr_module, "_run_ocr", alternate_ocr)

    result = ocr_module.ocr_image_file(path)

    assert result == alternate_pass
    assert calls[0][0] == (400, 600)
    assert calls[0][1] == "--psm 6"


def test_scanned_pdf_retries_after_zero_character_ocr(
    tmp_path, monkeypatch
):
    pdf_path = _scanned_pdf(tmp_path / "NOC.pdf")
    monkeypatch.setattr(
        document_extraction,
        "ocr_image",
        lambda image: OCRResult("", None, ()),
    )
    alternate_pass = OCRResult(
        "No Objection Certificate Department",
        82.0,
        (82.0,),
    )

    def alternate_ocr(image, *, config=None, timeout=None):
        assert config == "--psm 6"
        return alternate_pass

    monkeypatch.setattr(ocr_module, "_run_ocr", alternate_ocr)

    result = read_document(str(pdf_path))

    assert result["status"] == "ok"
    assert result["ocr_used"] is True
    assert result["text"] == alternate_pass.text
    assert result["ocr_confidence"] == 82.0


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract binary not installed")
def test_local_tesseract_smoke_test(tmp_path):
    image = Image.new("RGB", (1600, 300), "white")
    ImageDraw.Draw(image).text(
        (40, 50),
        "Resume Work Experience Education Skills",
        fill="black",
        font=ImageFont.load_default(size=64),
    )
    path = tmp_path / "smoke.png"
    image.save(path)

    result = read_document(str(path))

    assert result["ocr_used"] is True
    assert result["text"]
