import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter
from sqlmodel import Session, SQLModel, create_engine, select

from models import Requirement, UploadedFile, ValResult
from services import document_extraction, val_service
from services.requirement_schema import CategoryRequirementSchema
from services.ocr import OCRResult, OCRUnavailableError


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


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Create a temporary SQLite DB with seeded Requirements for pipeline tests."""
    db_path = tmp_path / "stage2_test.db"
    test_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(test_engine)

    requirements = [
        Requirement(name="Resume", allowed_extensions=json.dumps([".pdf", ".docx", ".doc", ".jpg", ".jpeg", ".png"])),
        Requirement(name="NOC", allowed_extensions=json.dumps([".pdf", ".docx"])),
        Requirement(name="Academic Transcript", allowed_extensions=json.dumps([".pdf", ".docx"])),
        Requirement(name="Marksheet", allowed_extensions=json.dumps([".pdf", ".jpg", ".jpeg", ".png"])),
        Requirement(name="Degree / Provisional Certificate", allowed_extensions=json.dumps([".pdf", ".jpg", ".jpeg", ".png"])),
        Requirement(name="Identity Proof", allowed_extensions=json.dumps([".pdf", ".jpg", ".jpeg"])),
        Requirement(name="Experience / Internship Certificate", allowed_extensions=json.dumps([".pdf", ".docx", ".jpg", ".jpeg"])),
    ]
    with Session(test_engine) as session:
        session.add_all(requirements)
        session.commit()

    monkeypatch.setattr(val_service, "engine", test_engine)
    return test_engine


def _insert_upload(engine, file_id: str, original_filename: str, file_path: Path):
    with Session(engine) as session:
        session.add(
            UploadedFile(
                id=file_id,
                original_filename=original_filename,
                stored_filename=file_path.name,
                extension=file_path.suffix.lower(),
                storage_path=str(file_path),
                status="uploaded",
            )
        )
        session.commit()


def _fetch_latest_result(engine, file_id: str) -> tuple[UploadedFile, ValResult | None]:
    with Session(engine) as session:
        db_file = session.get(UploadedFile, file_id)
        val_result = session.exec(
            select(ValResult).where(ValResult.file_id == file_id)
        ).first()
        return db_file, val_result


def _mock_content_classifier(monkeypatch, category: str | None, similarity: float = 0.82):
    def _fake_classify(text: str, requirement_names: list[str]) -> dict:
        return {
            "content_detected_type": category,
            "content_suggested_type": category or "Resume",
            "content_method": "content_hybrid",
            "content_similarity": similarity,
            "ambiguity_margin": 0.25,
            "matched_cues": ["cue_1", "cue_2"] if category else [],
            "matches": [{"category": category or "Resume", "similarity": similarity}],
            "decision_hint": "matched" if category else "needs_review",
            "reason": (
                f"Content identified as {category}."
                if category
                else "Content identification was inconclusive."
            ),
        }

    monkeypatch.setattr(val_service, "classify_document_content", _fake_classify)


def test_missing_file_persists_invalid(isolated_db, tmp_path):
    file_path = tmp_path / "missing_resume.pdf"
    _insert_upload(isolated_db, "missing_file", file_path.name, file_path)

    val_service.validate_uploaded_file("missing_file", str(file_path))

    db_file, val_result = _fetch_latest_result(isolated_db, "missing_file")
    details = json.loads(val_result.reasons)
    assert db_file.status == "invalid"
    assert val_result.decision == "invalid"
    assert val_result.detected_type is None
    assert details["reconciliation"]["reason_code"] == "upload_integrity_failure"


def test_empty_file_persists_invalid(isolated_db, tmp_path):
    file_path = tmp_path / "empty_resume.pdf"
    file_path.write_bytes(b"")
    _insert_upload(isolated_db, "empty_file", file_path.name, file_path)

    val_service.validate_uploaded_file("empty_file", str(file_path))

    db_file, val_result = _fetch_latest_result(isolated_db, "empty_file")
    details = json.loads(val_result.reasons)
    assert db_file.status == "invalid"
    assert val_result.decision == "invalid"
    assert val_result.detected_type is None
    assert details["reconciliation"]["reason_code"] == "upload_integrity_failure"


def test_noc_pdf_runs_the_same_extraction_and_content_pipeline(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "NOC.pdf",
        "No Objection Certificate issued by the Head of Department.",
    )
    _insert_upload(isolated_db, "noc_pipeline", "NOC.pdf", pdf_path)

    classifier_calls = []

    def classify_noc(text: str, requirement_names: list[str]) -> dict:
        classifier_calls.append((text, requirement_names))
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
            "decision_hint": "matched",
            "reason": "Content identified as NOC.",
        }

    monkeypatch.setattr(val_service, "classify_document_content", classify_noc)
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {"eligible_for_evaluation": False, "status": "draft"},
    )

    val_service.validate_uploaded_file("noc_pipeline", str(pdf_path))
    db_file, result = _fetch_latest_result(isolated_db, "noc_pipeline")
    details = json.loads(result.reasons)

    assert classifier_calls, "NOC.pdf must run content classification"
    assert db_file.status == "matched"
    assert result.decision == "matched"
    assert result.detected_type == "NOC"
    assert details["validation_method"] == "filename_rules"
    assert details["matched_alias"] == "noc"
    assert details["extraction"]["status"] == "ok"
    assert details["content_validation"]["executed"] is True
    assert details["content_validation"]["content_detected_type"] == "NOC"


def test_low_confidence_ocr_cannot_produce_a_match(
    isolated_db, tmp_path, monkeypatch
):
    image_path = tmp_path / "Resume.png"
    Image.new("RGB", (800, 200), "white").save(image_path)
    _insert_upload(isolated_db, "resume_low_conf", "Resume.png", image_path)
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult(
            "Resume Email candidate@example.com Work Experience Education Skills",
            10.0,
            (10.0,),
        ),
    )
    _mock_content_classifier(monkeypatch, "Resume")

    val_service.validate_uploaded_file("resume_low_conf", str(image_path))
    db_file, result = _fetch_latest_result(isolated_db, "resume_low_conf")
    details = json.loads(result.reasons)

    assert db_file.status == "needs_review"
    assert result.decision == "needs_review"
    assert result.detected_type is None
    assert details["content_validation"]["extraction_status"] == "low_confidence"
    assert details["content_validation"]["content_detected_type"] == "Resume"


def test_ocr_engine_unavailable_routes_to_review(
    isolated_db, tmp_path, monkeypatch
):
    image_path = tmp_path / "Resume.png"
    Image.new("RGB", (800, 200), "white").save(image_path)
    _insert_upload(isolated_db, "resume_ocr_missing", "Resume.png", image_path)
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: (_ for _ in ()).throw(
            OCRUnavailableError("Tesseract OCR is not installed or configured.")
        ),
    )

    val_service.validate_uploaded_file("resume_ocr_missing", str(image_path))
    db_file, result = _fetch_latest_result(isolated_db, "resume_ocr_missing")
    details = json.loads(result.reasons)

    assert db_file.status == "needs_review"
    assert result.decision == "needs_review"
    assert details["content_validation"]["extraction_status"] == "ocr_unavailable"
    assert "tesseract" in details["content_validation"]["extraction_error"].lower()


def test_unexpected_extraction_failure_is_persisted_as_processing_failed(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = tmp_path / "Resume.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    _insert_upload(isolated_db, "resume_extract_fail", "Resume.pdf", pdf_path)
    monkeypatch.setattr(
        val_service,
        "read_document",
        lambda path: {
            "status": "extraction_failed",
            "text": "",
            "characters": 0,
            "word_count": 0,
            "error": "safe diagnostic",
        },
    )

    val_service.validate_uploaded_file("resume_extract_fail", str(pdf_path))
    db_file, result = _fetch_latest_result(isolated_db, "resume_extract_fail")
    details = json.loads(result.reasons)

    assert db_file.status == "processing_failed"
    assert result.decision == "processing_failed"
    assert details["reason"] == "Document extraction failed unexpectedly."


def test_repeated_validation_updates_latest_result_without_duplicate_rows(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "resume_repeat", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume")

    val_service.validate_uploaded_file("resume_repeat", str(pdf_path))
    with Session(isolated_db) as session:
        first_result = session.exec(
            select(ValResult).where(ValResult.file_id == "resume_repeat")
        ).one()
        first_id = first_result.id

    val_service.validate_uploaded_file("resume_repeat", str(pdf_path))

    with Session(isolated_db) as session:
        results = session.exec(
            select(ValResult).where(ValResult.file_id == "resume_repeat")
        ).all()

    assert len(results) == 1
    assert results[0].id == first_id
    assert results[0].decision == "matched"
    assert results[0].validation_time is not None


@pytest.mark.parametrize(
    ("content_category", "filename"),
    [
        ("NOC", "Resume.pdf"),
        ("Marksheet", "Resume.pdf"),
        ("Resume", "Marksheet.pdf"),
        ("Academic Transcript", "Marksheet.pdf"),
        ("Marksheet", "Academic_Transcript.pdf"),
        ("Identity Proof", "Academic_Transcript.pdf"),
        ("Academic Transcript", "Identity_Proof.pdf"),
        ("Experience / Internship Certificate", "Identity_Proof.pdf"),
        ("Identity Proof", "Experience_Certificate.pdf"),
        ("Degree / Provisional Certificate", "Experience_Certificate.pdf"),
        ("Experience / Internship Certificate", "Degree_Certificate.pdf"),
        ("NOC", "Degree_Certificate.pdf"),
    ],
)
def test_filename_content_mismatch_across_categories_needs_review(
    isolated_db, tmp_path, monkeypatch, content_category, filename
):
    pdf_path = _build_text_pdf(tmp_path / filename, "Synthetic readable document.")
    file_id = f"mismatch_{filename.split('.')[0]}_{content_category}".lower()
    file_id = file_id.replace(" / ", "_").replace(" ", "_")
    _insert_upload(isolated_db, file_id, filename, pdf_path)
    _mock_content_classifier(monkeypatch, content_category)

    val_service.validate_uploaded_file(file_id, str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, file_id)
    details = json.loads(val_result.reasons)

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None
    assert details["content_validation"]["content_detected_type"] == content_category


def test_conflicting_filename_aliases_do_not_override_content_mismatch(
    isolated_db, tmp_path, monkeypatch
):
    filename = "16_mismatch_noc_filename_resume_content.docx"
    file_path = tmp_path / filename
    file_path.write_bytes(b"synthetic test document")
    _insert_upload(isolated_db, "mixed_filename", filename, file_path)
    monkeypatch.setattr(
        val_service,
        "read_document",
        lambda path: {
            "status": "ok",
            "text": "Resume content.",
            "characters": 14,
            "word_count": 2,
        },
    )
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("ambiguous rule matches must not use semantic fallback")
        ),
    )
    _mock_content_classifier(monkeypatch, "Resume")

    val_service.validate_uploaded_file("mixed_filename", str(file_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "mixed_filename")
    details = json.loads(val_result.reasons)

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None
    assert details["content_validation"]["content_detected_type"] == "Resume"


def test_content_mismatch_and_disallowed_extension_remains_invalid(
    isolated_db, tmp_path, monkeypatch
):
    file_path = tmp_path / "Marksheet.docx"
    file_path.write_bytes(b"synthetic test document")
    _insert_upload(isolated_db, "mark_docx_mismatch", "Marksheet.docx", file_path)
    monkeypatch.setattr(
        val_service,
        "read_document",
        lambda path: {
            "status": "ok",
            "text": "Resume content.",
            "characters": 14,
            "word_count": 2,
        },
    )
    _mock_content_classifier(monkeypatch, "Resume")

    val_service.validate_uploaded_file("mark_docx_mismatch", str(file_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "mark_docx_mismatch")
    details = json.loads(val_result.reasons)

    assert db_file.status == "invalid"
    assert val_result.decision == "invalid"
    assert val_result.detected_type is None
    assert details["content_validation"]["content_detected_type"] == "Resume"


def test_missing_requirement_schema_does_not_block_match(
    isolated_db, tmp_path, monkeypatch
):
    """Test 10: no schema at all -> Phase 1 + Phase 2 agreement still matches."""
    pdf_path = _build_text_pdf(
        tmp_path / "Academic_Transcript.pdf",
        "Official Academic Transcript Semester CGPA Credits Courses Grades",
    )
    _insert_upload(isolated_db, "transcript_no_schema", "Academic_Transcript.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Academic Transcript")
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {
            "found": False,
            "eligible_for_evaluation": False,
            "schema_status": None,
            "canonical_category": None,
            "schema_version": None,
            "reason": f"No requirement schema is configured for '{category}'.",
        },
    )

    val_service.validate_uploaded_file("transcript_no_schema", str(pdf_path))
    db_file, val_result = _fetch_latest_result(
        isolated_db, "transcript_no_schema"
    )
    details = json.loads(val_result.reasons)

    assert db_file.status == "matched"
    assert val_result.decision == "matched"
    assert val_result.detected_type == "Academic Transcript"
    assert details["requirement_evaluation"]["schema_lookup"]["found"] is False


def test_requirement_evaluation_failure_does_not_block_match(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "resume_eval_fail", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume")
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {
            "found": True,
            "eligible_for_evaluation": True,
            "schema_status": "active",
            "reason": "",
        },
    )
    monkeypatch.setattr(
        val_service,
        "get_requirement_schema",
        lambda category, active_only: object(),
    )
    monkeypatch.setattr(
        val_service,
        "evaluate_requirements",
        lambda schema, document_text: (_ for _ in ()).throw(RuntimeError("eval boom")),
    )

    val_service.validate_uploaded_file("resume_eval_fail", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "resume_eval_fail")

    assert db_file.status == "matched"
    assert val_result.decision == "matched"
    assert val_result.detected_type == "Resume"


def test_resume_pdf_agreement_matches(isolated_db, tmp_path, monkeypatch):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "res_ok", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume", similarity=0.79)

    val_service.validate_uploaded_file("res_ok", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_ok")
    details = json.loads(val_result.reasons)

    # Resume schema is draft -> diagnostics only; the decision must not depend
    # on requirement schemas (Phase 2C is out of the validation workflow).
    assert db_file.status == "matched"
    assert val_result.detected_type == "Resume"
    assert val_result.decision == "matched"
    assert details["content_validation"]["content_similarity"] == 0.79
    assert "requirement_evaluation" in details
    assert details["requirement_evaluation"]["category"] == "Resume"
    assert details["requirement_evaluation"]["schema_lookup"]["schema_status"] == "draft"


def test_active_schema_missing_from_registry_does_not_block_match(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "resume_schema_missing", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume")
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {
            "found": True,
            "eligible_for_evaluation": True,
            "schema_status": "active",
            "reason": "",
        },
    )
    monkeypatch.setattr(
        val_service,
        "get_requirement_schema",
        lambda category, active_only: None,
    )

    val_service.validate_uploaded_file("resume_schema_missing", str(pdf_path))
    db_file, val_result = _fetch_latest_result(
        isolated_db, "resume_schema_missing"
    )
    details = json.loads(val_result.reasons)

    # Missing schema must not affect a successful Phase 1 + Phase 2 result.
    assert db_file.status == "matched"
    assert val_result.decision == "matched"
    assert val_result.detected_type == "Resume"
    assert details["requirement_evaluation"]["category"] == "Resume"
    assert "Active schema not found" in details["requirement_evaluation"]["error"]


def test_requirement_evaluation_persists_only_redacted_bounded_snippets(
    isolated_db, tmp_path, monkeypatch
):
    extracted_text = (
        "Resume FULL_DOCUMENT_SECRET Contact john.doe@example.com "
        "Reference 12345678"
    )
    pdf_path = _build_text_pdf(tmp_path / "Resume.pdf", extracted_text)
    _insert_upload(isolated_db, "resume_privacy", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume")
    schema = CategoryRequirementSchema.model_validate(
        {
            "category": "Resume",
            "schema_version": "1.0.0",
            "schema_status": "active",
            "mandatory_fields": [
                {
                    "field_id": "email",
                    "label": "Email",
                    "evidence": {
                        "evidence_type": "regex",
                        "patterns": [r"[A-Za-z0-9._%+-]+@example\.com"],
                    },
                },
                {
                    "field_id": "reference",
                    "label": "Reference",
                    "evidence": {
                        "evidence_type": "regex",
                        "patterns": [r"\d{8}"],
                    },
                },
            ],
        }
    )
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {
            "found": True,
            "eligible_for_evaluation": True,
            "schema_status": "active",
            "reason": "",
        },
    )
    monkeypatch.setattr(
        val_service,
        "get_requirement_schema",
        lambda category, active_only: schema,
    )

    val_service.validate_uploaded_file("resume_privacy", str(pdf_path))
    _, val_result = _fetch_latest_result(isolated_db, "resume_privacy")
    details = json.loads(val_result.reasons)
    requirement_evaluation = details["requirement_evaluation"]
    snippets = [
        snippet
        for field in requirement_evaluation["field_evaluations"]
        for snippet in field["evidence_snippets"]
    ]

    assert extracted_text not in val_result.reasons
    assert "FULL_DOCUMENT_SECRET" not in val_result.reasons
    assert snippets
    assert any("[REDACTED]@example.com" in snippet for snippet in snippets)
    assert any("[REDACTED]" in snippet for snippet in snippets)
    assert all(len(snippet) <= 120 for snippet in snippets)


def test_resume_pdf_with_inconclusive_content_returns_needs_review(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "This readable PDF does not clearly match any document category.",
    )
    _insert_upload(isolated_db, "res_weak", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, None, similarity=0.22)

    val_service.validate_uploaded_file("res_weak", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_weak")

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None


def test_inconclusive_filename_with_strong_noc_content_stays_needs_review(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Document1.pdf",
        "To Whom It May Concern No Objection Certificate Head of Department",
    )
    _insert_upload(isolated_db, "doc1_noc", "Document1.pdf", pdf_path)
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda filename, requirement_names: {
            "detected_type": None,
            "suggested_type": "NOC",
            "best_similarity": 0.21,
            "decision": "needs_review",
            "matches": [{"category": "NOC", "similarity": 0.21}],
            "reason": "Filename semantic similarity is below the required threshold.",
        },
    )
    _mock_content_classifier(monkeypatch, "NOC", similarity=0.88)

    val_service.validate_uploaded_file("doc1_noc", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "doc1_noc")
    details = json.loads(val_result.reasons)

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None
    assert details["content_validation"]["content_detected_type"] == "NOC"
    assert details["content_validation"]["content_suggested_type"] == "NOC"
    assert "filename did not establish" in details["reason"].lower()


def test_corrupt_permitted_image_returns_needs_review(
    isolated_db, tmp_path
):
    img_path = tmp_path / "My_Resume.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0dummy-jpeg")
    _insert_upload(isolated_db, "res_jpg", "My_Resume.jpg", img_path)

    val_service.validate_uploaded_file("res_jpg", str(img_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_jpg")
    details = json.loads(val_result.reasons)

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None
    assert details["content_validation"]["extraction_status"] == "unreadable"


def test_category_disallowed_extension_still_returns_invalid(
    isolated_db, tmp_path
):
    docx_path = tmp_path / "Marksheet.docx"
    docx_path.write_bytes(b"dummy docx bytes")
    _insert_upload(isolated_db, "mark_docx", "Marksheet.docx", docx_path)

    val_service.validate_uploaded_file("mark_docx", str(docx_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "mark_docx")

    assert db_file.status == "invalid"
    assert val_result.decision == "invalid"


def test_scanned_and_encrypted_pdfs_return_needs_review(isolated_db, tmp_path):
    scanned_path = tmp_path / "Resume.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with scanned_path.open("wb") as handle:
        writer.write(handle)
    _insert_upload(isolated_db, "res_scan", "Resume.pdf", scanned_path)

    val_service.validate_uploaded_file("res_scan", str(scanned_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_scan")
    assert db_file.status == "needs_review"
    assert json.loads(val_result.reasons)["content_validation"]["extraction_status"] == "empty_or_scanned"

    enc_path = tmp_path / "Transcript.pdf"
    enc_writer = PdfWriter()
    enc_writer.add_blank_page(width=612, height=792)
    enc_writer.encrypt("pw123")
    with enc_path.open("wb") as handle:
        enc_writer.write(handle)
    _insert_upload(isolated_db, "enc_pdf", "Transcript.pdf", enc_path)

    val_service.validate_uploaded_file("enc_pdf", str(enc_path))
    db_file2, val_result2 = _fetch_latest_result(isolated_db, "enc_pdf")
    assert db_file2.status == "needs_review"
    assert json.loads(val_result2.reasons)["content_validation"]["extraction_status"] == "encrypted"


def test_semantic_filename_fallback_with_matching_content_matches(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Anshuman_Professional_Profile.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "res_semantic", "Anshuman_Professional_Profile.pdf", pdf_path)
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda filename, requirement_names: {
            "detected_type": "Resume",
            "suggested_type": "Resume",
            "best_similarity": 0.71,
            "decision": "matched",
            "matches": [{"category": "Resume", "similarity": 0.71}],
            "reason": "Category identified through semantic filename matching.",
        },
    )
    _mock_content_classifier(monkeypatch, "Resume", similarity=0.80)

    val_service.validate_uploaded_file("res_semantic", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_semantic")
    details = json.loads(val_result.reasons)

    assert db_file.status == "matched"
    assert val_result.decision == "matched"
    assert val_result.detected_type == "Resume"
    assert details["validation_method"] == "filename_semantic"
    assert details["content_validation"]["content_detected_type"] == "Resume"


def test_semantic_filename_fallback_with_mismatching_content_needs_review(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Anshuman_Professional_Profile.pdf",
        "To Whom It May Concern No Objection Certificate Head of Department",
    )
    _insert_upload(isolated_db, "res_semantic_bad", "Anshuman_Professional_Profile.pdf", pdf_path)
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda filename, requirement_names: {
            "detected_type": "Resume",
            "suggested_type": "Resume",
            "best_similarity": 0.71,
            "decision": "matched",
            "matches": [{"category": "Resume", "similarity": 0.71}],
            "reason": "Category identified through semantic filename matching.",
        },
    )
    _mock_content_classifier(monkeypatch, "NOC", similarity=0.84)

    val_service.validate_uploaded_file("res_semantic_bad", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "res_semantic_bad")
    details = json.loads(val_result.reasons)

    assert db_file.status == "needs_review"
    assert val_result.decision == "needs_review"
    assert val_result.detected_type is None
    assert details["content_validation"]["content_detected_type"] == "NOC"


def test_disabled_requirement_schema_does_not_block_match(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(
        tmp_path / "Resume.pdf",
        "Anshuman Sharma Email a@b.com Work Experience Education Skills",
    )
    _insert_upload(isolated_db, "resume_schema_disabled", "Resume.pdf", pdf_path)
    _mock_content_classifier(monkeypatch, "Resume")
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {
            "found": True,
            "eligible_for_evaluation": False,
            "schema_status": "disabled",
            "reason": (
                f"Requirement schema for '{category}' is disabled "
                "and not eligible for automated evaluation."
            ),
        },
    )

    val_service.validate_uploaded_file("resume_schema_disabled", str(pdf_path))
    db_file, val_result = _fetch_latest_result(
        isolated_db, "resume_schema_disabled"
    )
    details = json.loads(val_result.reasons)

    assert db_file.status == "matched"
    assert val_result.decision == "matched"
    assert val_result.detected_type == "Resume"
    assert details["requirement_evaluation"]["schema_lookup"]["schema_status"] == "disabled"


def test_processing_failed_persists_failure_result(
    isolated_db, tmp_path, monkeypatch
):
    pdf_path = _build_text_pdf(tmp_path / "Resume.pdf", "Resume content")
    _insert_upload(isolated_db, "fail_case", "Resume.pdf", pdf_path)

    monkeypatch.setattr(
        val_service,
        "match_filename",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    val_service.validate_uploaded_file("fail_case", str(pdf_path))
    db_file, val_result = _fetch_latest_result(isolated_db, "fail_case")

    assert db_file.status == "processing_failed"
    assert val_result.decision == "processing_failed"
    assert json.loads(val_result.reasons)["reason"] == (
        "Validation could not be completed due to an internal processing error."
    )
