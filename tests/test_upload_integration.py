import io
import json
import stat
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image
from sqlmodel import Session, create_engine, select

import database
import main
from models import Requirement, UploadedFile, ValResult
from services import val_service
from services.ocr import OCRResult


EXPECTED_CATEGORIES = {
    "Resume",
    "NOC",
    "Academic Transcript",
    "Marksheet",
    "Degree / Provisional Certificate",
    "Identity Proof",
    "Experience / Internship Certificate",
}


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    test_engine = create_engine(
        f"sqlite:///{tmp_path / 'upload_test.db'}",
        connect_args={"check_same_thread": False},
    )
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "upload_test.db")
    monkeypatch.setattr(val_service, "engine", test_engine)
    monkeypatch.setattr(main, "UPLOAD_DIR", upload_dir)

    with TestClient(main.app) as client:
        yield client, test_engine, upload_dir


def _docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    contents = io.BytesIO()
    document.save(contents)
    return contents.getvalue()


def _image_bytes(image_format: str) -> bytes:
    image = Image.new("RGB", (800, 240), "white")
    contents = io.BytesIO()
    image.save(contents, format=image_format)
    return contents.getvalue()


def test_upload_runs_noc_pipeline_and_persists_result(api_client, monkeypatch):
    client, test_engine, upload_dir = api_client

    def classify_content(text: str, requirement_names: list[str]) -> dict:
        assert "No Objection Certificate" in text
        assert "NOC" in requirement_names
        return {
            "content_detected_type": "NOC",
            "content_suggested_type": "NOC",
            "content_method": "content_hybrid",
            "content_similarity": 0.84,
            "ambiguity_margin": 0.2,
            "matched_cues": ["no_objection_phrase", "issuing_authority"],
            "matches": [{"category": "NOC", "similarity": 0.84}],
            "reason": "Content identified as NOC.",
        }

    monkeypatch.setattr(
        val_service, "classify_document_content", classify_content
    )
    document = _docx_bytes(
        "No Objection Certificate issued by the Head of Department."
    )
    response = client.post(
        "/upload",
        files={
            "file": (
                "../NOC.docx",
                document,
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["original_filename"] == "NOC.docx"
    assert payload["status"] == "uploaded"
    assert len(list(upload_dir.iterdir())) == 1

    with Session(test_engine) as session:
        uploaded = session.get(UploadedFile, payload["file_id"])
        result = session.exec(
            select(ValResult).where(ValResult.file_id == payload["file_id"])
        ).one()
        categories = [
            requirement.name
            for requirement in session.exec(select(Requirement)).all()
        ]

    assert set(categories) == EXPECTED_CATEGORIES
    assert len(categories) == len(EXPECTED_CATEGORIES)
    assert uploaded.storage_path.endswith(payload["stored_filename"])
    assert stat.S_IMODE(Path(uploaded.storage_path).stat().st_mode) == 0o600
    assert stat.S_IMODE(upload_dir.stat().st_mode) == 0o700
    assert uploaded.status == "matched"
    assert result.decision == "matched"
    assert result.detected_type == "NOC"
    details = json.loads(result.reasons)
    assert details["validation_method"] == "filename_rules"
    assert details["extension"] == ".docx"
    assert details["content_validation"]["executed"] is True
    assert details["content_validation"]["extraction_status"] == "ok"

    database.init_db()
    with Session(test_engine) as session:
        categories_after_reinitialization = [
            requirement.name
            for requirement in session.exec(select(Requirement)).all()
        ]
    assert set(categories_after_reinitialization) == EXPECTED_CATEGORIES
    assert len(categories_after_reinitialization) == len(EXPECTED_CATEGORIES)


def _scanned_pdf_bytes() -> bytes:
    """Build an image-only PDF so the production PDF path must invoke OCR."""
    image = Image.new("RGB", (1200, 420), "white")
    contents = io.BytesIO()
    image.save(contents, format="PDF", resolution=150)
    return contents.getvalue()


def test_upload_scanned_noc_pdf_runs_ocr_and_matches(api_client, monkeypatch):
    client, test_engine, _ = api_client
    extracted_text = (
        "NO OBJECTION CERTIFICATE\n"
        "To Whom It May Concern\n"
        "The Head of Department hereby grants permission."
    )
    ocr_calls = []

    def fake_ocr(image):
        ocr_calls.append(image.size)
        return OCRResult(extracted_text, 94.0, (92.0, 96.0))

    def classify_content(text: str, requirement_names: list[str]) -> dict:
        assert text == extracted_text
        assert "NOC" in requirement_names
        return {
            "content_detected_type": "NOC",
            "content_suggested_type": "NOC",
            "content_method": "content_hybrid",
            "content_similarity": 0.91,
            "ambiguity_margin": 0.24,
            "matched_cues": ["no_objection_phrase", "issuing_authority"],
            "matches": [{"category": "NOC", "similarity": 0.91}],
            "reason": "Scanned document content identified as NOC.",
        }

    # Patch the OCR function used by the real PDF extraction implementation.
    monkeypatch.setattr("services.document_extraction.ocr_image", fake_ocr)
    monkeypatch.setattr(
        val_service, "classify_document_content", classify_content
    )
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {"eligible_for_evaluation": False, "status": "draft"},
    )

    response = client.post(
        "/upload",
        files={"file": ("NOC.pdf", _scanned_pdf_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    file_id = response.json()["file_id"]
    with Session(test_engine) as session:
        uploaded = session.get(UploadedFile, file_id)
        result = session.exec(
            select(ValResult).where(ValResult.file_id == file_id)
        ).one()

    details = json.loads(result.reasons)
    content = details["content_validation"]
    assert len(ocr_calls) == 1
    assert uploaded.status == "matched"
    assert result.decision == "matched"
    assert result.detected_type == "NOC"
    assert details["extraction"]["status"] == "ok"
    assert details["extraction"]["method"] == "pdf_text_ocr"
    assert content["executed"] is True
    assert content["extraction_method"] == "pdf_text_ocr"
    assert content["ocr_used"] is True
    assert content["ocr_confidence"] == 94.0
    assert content["content_detected_type"] == "NOC"


def test_upload_noc_pdf_runs_extraction_and_content_matching(
    api_client, monkeypatch
):
    client, test_engine, _ = api_client
    calls = {"extraction": 0, "classification": 0}

    def fake_read_document(path: str) -> dict:
        calls["extraction"] += 1
        return {
            "status": "ok",
            "text": "No Objection Certificate issued by the Head of Department.",
            "characters": 58,
            "word_count": 9,
            "source_format": "pdf",
            "method": "test_extractor",
            "ocr_used": False,
            "warnings": [],
            "pages": [],
        }

    def fake_classify(text: str, requirement_names: list[str]) -> dict:
        calls["classification"] += 1
        assert "No Objection Certificate" in text
        assert "NOC" in requirement_names
        return {
            "content_detected_type": "NOC",
            "content_suggested_type": "NOC",
            "content_method": "content_hybrid",
            "content_similarity": 0.9,
            "ambiguity_margin": 0.2,
            "matched_cues": ["no_objection_phrase"],
            "matches": [{"category": "NOC", "similarity": 0.9}],
            "reason": "Content identified as NOC.",
        }

    monkeypatch.setattr(val_service, "read_document", fake_read_document)
    monkeypatch.setattr(val_service, "classify_document_content", fake_classify)
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {"eligible_for_evaluation": False, "status": "draft"},
    )

    response = client.post(
        "/upload",
        files={"file": ("NOC.pdf", b"%PDF-1.4\nplaceholder\n", "application/pdf")},
    )

    assert response.status_code == 200
    file_id = response.json()["file_id"]
    with Session(test_engine) as session:
        uploaded = session.get(UploadedFile, file_id)
        result = session.exec(
            select(ValResult).where(ValResult.file_id == file_id)
        ).one()

    details = json.loads(result.reasons)
    assert calls == {"extraction": 1, "classification": 1}
    assert uploaded.status == "matched"
    assert result.decision == "matched"
    assert result.detected_type == "NOC"
    assert details["extraction"]["status"] == "ok"
    assert details["content_validation"]["executed"] is True
    assert details["content_validation"]["content_detected_type"] == "NOC"


@pytest.mark.parametrize(
    ("extension", "image_format"),
    [(".png", "PNG"), (".jpg", "JPEG"), (".jpeg", "JPEG")],
)
def test_image_upload_runs_ocr_classification_and_persists_result(
    api_client, monkeypatch, extension, image_format
):
    client, test_engine, _ = api_client
    extracted_text = (
        "Resume Email candidate@example.com Work Experience Education Skills"
    )
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult(extracted_text, 92.0, (90.0, 94.0)),
    )

    def classify_content(text: str, requirement_names: list[str]) -> dict:
        assert text == extracted_text
        assert "Resume" in requirement_names
        return {
            "content_detected_type": "Resume",
            "content_suggested_type": "Resume",
            "content_method": "content_hybrid",
            "content_similarity": 0.88,
            "ambiguity_margin": 0.20,
            "matched_cues": ["experience_section", "education_section"],
            "matches": [{"category": "Resume", "similarity": 0.88}],
            "reason": "Content identified as Resume.",
        }

    monkeypatch.setattr(
        val_service, "classify_document_content", classify_content
    )
    response = client.post(
        "/upload",
        files={
            "file": (
                f"Resume{extension}",
                _image_bytes(image_format),
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 200
    file_id = response.json()["file_id"]
    with Session(test_engine) as session:
        uploaded = session.get(UploadedFile, file_id)
        result = session.exec(
            select(ValResult).where(ValResult.file_id == file_id)
        ).one()

    details = json.loads(result.reasons)
    assert uploaded.status == "matched"
    assert result.decision == "matched"
    assert result.detected_type == "Resume"
    assert details["content_validation"]["extraction_method"] == "ocr"
    assert details["content_validation"]["ocr_used"] is True
    assert details["content_validation"]["ocr_confidence"] == 92.0
    assert details["content_validation"]["content_detected_type"] == "Resume"


def test_upload_rejects_mismatched_file_signature_without_persisting(api_client):
    client, test_engine, upload_dir = api_client
    response = client.post(
        "/upload",
        files={"file": ("Resume.pdf", b"not a PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "File content does not match the selected format"
    )
    assert list(upload_dir.iterdir()) == []
    with Session(test_engine) as session:
        assert session.exec(select(UploadedFile)).all() == []


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("Resume.png", b"not a PNG"),
        ("Resume.jpg", b"not a JPEG"),
        ("Resume.jpeg", b"not a JPEG"),
    ],
)
def test_upload_rejects_invalid_image_signature(api_client, filename, content):
    client, test_engine, upload_dir = api_client
    response = client.post(
        "/upload",
        files={"file": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "File content does not match the selected format"
    )
    assert list(upload_dir.iterdir()) == []
    with Session(test_engine) as session:
        assert session.exec(select(UploadedFile)).all() == []


def test_interrupted_uploads_are_persisted_as_processing_failed(api_client):
    _, test_engine, _ = api_client
    with Session(test_engine) as session:
        session.add_all(
            [
                UploadedFile(
                    id="interrupted_processing",
                    original_filename="Resume.pdf",
                    stored_filename="interrupted_processing.pdf",
                    extension=".pdf",
                    storage_path="/missing/processing.pdf",
                    status="processing",
                ),
                UploadedFile(
                    id="interrupted_upload",
                    original_filename="NOC.pdf",
                    stored_filename="interrupted_upload.pdf",
                    extension=".pdf",
                    storage_path="/missing/upload.pdf",
                    status="uploaded",
                ),
            ]
        )
        session.commit()

    database.fail_interrupted_uploads()
    database.fail_interrupted_uploads()

    with Session(test_engine) as session:
        files = session.exec(
            select(UploadedFile).where(
                UploadedFile.id.in_(
                    ["interrupted_processing", "interrupted_upload"]
                )
            )
        ).all()
        results = session.exec(
            select(ValResult).where(
                ValResult.file_id.in_(
                    ["interrupted_processing", "interrupted_upload"]
                )
            )
        ).all()

    assert {uploaded.status for uploaded in files} == {"processing_failed"}
    assert {result.decision for result in results} == {"processing_failed"}
    assert len(results) == 2


def test_upload_preserves_file_when_validation_scheduling_fails(
    api_client, monkeypatch
):
    client, test_engine, upload_dir = api_client

    def fail_scheduling(self, func, *args, **kwargs):
        raise RuntimeError("scheduling error")

    monkeypatch.setattr(main.BackgroundTasks, "add_task", fail_scheduling)
    response = client.post(
        "/upload",
        files={
            "file": (
                "NOC.docx",
                _docx_bytes("No Objection Certificate from the Head of Department."),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "File was stored but validation could not be scheduled"
    )
    with Session(test_engine) as session:
        uploaded_files = session.exec(select(UploadedFile)).all()
        assert len(uploaded_files) == 1
        uploaded = uploaded_files[0]
        results = session.exec(
            select(ValResult).where(ValResult.file_id == uploaded.id)
        ).all()

    assert len(results) == 1
    result = results[0]
    assert Path(uploaded.storage_path).is_file()
    assert Path(uploaded.storage_path).parent == upload_dir
    assert list(upload_dir.iterdir()) == [Path(uploaded.storage_path)]
    assert uploaded.status == "processing_failed"
    assert result.decision == "processing_failed"
    assert "could not be scheduled" in json.loads(result.reasons)["reason"].lower()
