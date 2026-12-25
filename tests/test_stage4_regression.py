"""Stage 4 regressions driven by the current read-only Requirements table."""

import json
import ast
import io
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select

from models import Requirement, UploadedFile, ValResult
import database
import main
from services import content_match, val_service
from services.content_categories import CONTENT_CATEGORIES
from services.document_reader import read_document
from services.ocr import OCRResult


GLOBAL_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".jpg",
    ".jpeg",
    ".png",
}
TEST_REQUIREMENTS = [
    *database.DEFAULT_REQUIREMENTS,
    ("Bottle", [".jpg", ".jpeg"]),
    ("Monitor", [".jpg", ".jpeg"]),
    ("Fire Extinguisher", [".jpg", ".jpeg"]),
]
_MATCH_STAGE1_CATEGORY = object()


def _test_requirement_rows() -> list[tuple[int, str, str]]:
    return [
        (row_id, name, json.dumps(extensions))
        for row_id, (name, extensions) in enumerate(TEST_REQUIREMENTS, start=1)
    ]


def _seed_test_requirements(test_engine) -> list[tuple[int, str, str]]:
    rows = _test_requirement_rows()
    with Session(test_engine) as session:
        session.add_all(
            [
                Requirement(
                    id=row_id,
                    name=name,
                    allowed_extensions=allowed_extensions,
                )
                for row_id, name, allowed_extensions in rows
            ]
        )
        session.commit()
    return rows


@pytest.fixture
def validation_harness(tmp_path, monkeypatch):
    test_engine = create_engine(
        f"sqlite:///{tmp_path / 'stage4_requirements.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(test_engine)
    rows = _seed_test_requirements(test_engine)

    state = {
        "category": None,
        "content_category": None,
        "document_reads": [],
        "visual_targets": [],
        "counter": 0,
    }

    monkeypatch.setattr(val_service, "engine", test_engine)
    monkeypatch.setattr(
        val_service,
        "match_filename",
        lambda filename, requirement_names: (state["category"], "synthetic test alias"),
    )
    monkeypatch.setattr(
        val_service,
        "find_filename_categories",
        lambda filename, requirement_names: {state["category"]},
    )
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda **kwargs: pytest.fail("Confirmed synthetic filename should not use fallback"),
    )

    def fake_read_document(path):
        state["document_reads"].append(Path(path).name)
        return {
            "status": "ok",
            "text": "Synthetic regression fixture text with no personal information.",
            "characters": 60,
            "word_count": 8,
            "source_format": Path(path).suffix.lstrip("."),
            "method": "synthetic_test",
            "ocr_used": False,
            "ocr_confidence": None,
            "page_count": 1,
            "pages": [],
            "warnings": [],
            "error": None,
        }

    def fake_classify(text, requirement_names):
        category = state["content_category"]
        return {
            "content_detected_type": category,
            "content_suggested_type": category,
            "content_method": "content_hybrid",
            "content_similarity": 0.9,
            "ambiguity_margin": 0.2,
            "matched_cues": ["synthetic_test"],
            "matches": (
                [{"category": category, "similarity": 0.9}]
                if category
                else []
            ),
            "reason": (
                f"Synthetic content identified as {category}."
                if category
                else "Synthetic content is inconclusive."
            ),
        }

    class VisualProbe:
        def __init__(self, visual_encoder):
            self.visual_encoder = visual_encoder

        def evaluate(
            self,
            image,
            eligible_requirement_names,
            target_requirement_name=None,
        ):
            state["visual_targets"].append(target_requirement_name)
            ranked = [
                {
                    "requirement_name": target_requirement_name,
                    "similarity": 0.2,
                },
                *[
                    {"requirement_name": name, "similarity": 0.05}
                    for name in eligible_requirement_names
                    if name != target_requirement_name
                ],
            ]
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_matches": ranked,
                "visual_top1_top2_margin": 0.15,
                "reason": "Synthetic routing probe.",
            }

    monkeypatch.setattr(val_service, "read_document", fake_read_document)
    monkeypatch.setattr(val_service, "classify_document_content", fake_classify)
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda category: {"eligible_for_evaluation": False, "status": "draft"},
    )
    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)

    def run(
        category: str,
        extension: str,
        content_category=_MATCH_STAGE1_CATEGORY,
    ):
        state["category"] = category
        state["content_category"] = (
            category
            if content_category is _MATCH_STAGE1_CATEGORY
            else content_category
        )
        state["counter"] += 1
        file_id = f"stage4_{state['counter']}"
        path = tmp_path / f"synthetic_{state['counter']}{extension}"
        path.write_bytes(b"synthetic non-empty fixture")
        with Session(test_engine) as session:
            session.add(
                UploadedFile(
                    id=file_id,
                    original_filename=path.name,
                    stored_filename=path.name,
                    extension=extension,
                    storage_path=str(path),
                    status="uploaded",
                )
            )
            session.commit()

        val_service.validate_uploaded_file(file_id, str(path))
        with Session(test_engine) as session:
            uploaded = session.get(UploadedFile, file_id)
            result = session.exec(
                select(ValResult).where(ValResult.file_id == file_id)
            ).one()
        return uploaded, result, json.loads(result.reasons)

    yield SimpleNamespace(
        engine=test_engine,
        rows=rows,
        state=state,
        run=run,
    )
    test_engine.dispose()


def test_configured_requirement_extensions_control_validation(validation_harness):
    harness = validation_harness
    names = {row[1] for row in harness.rows}
    assert {
        "Resume",
        "NOC",
        "Academic Transcript",
        "Marksheet",
        "Degree / Provisional Certificate",
        "Identity Proof",
        "Experience / Internship Certificate",
        "Bottle",
        "Monitor",
        "Fire Extinguisher",
    } <= names

    for row_id, name, configured in harness.rows:
        requirement = Requirement(
            id=row_id,
            name=name,
            allowed_extensions=configured,
        )
        allowed = val_service.get_allowed_extensions(requirement)
        configured_values = json.loads(configured)
        expected = {
            value.casefold().strip()
            if value.casefold().strip().startswith(".")
            else f".{value.casefold().strip()}"
            for value in configured_values
        }
        assert set(allowed) == expected
        assert set(allowed) <= GLOBAL_UPLOAD_EXTENSIONS

        for extension in allowed:
            _, result, _ = harness.run(name, extension)
            assert result.decision == "matched", (name, extension)

        disallowed = sorted(GLOBAL_UPLOAD_EXTENSIONS - set(allowed))
        if not disallowed:
            continue
        for extension in disallowed:
            _, result, _ = harness.run(name, extension, content_category=None)
            assert result.decision == "invalid", (name, extension)


@pytest.mark.parametrize("extension", [".jpg", ".jpeg"])
def test_visual_routing_is_limited_to_image_only_requirements(
    validation_harness,
    extension,
):
    harness = validation_harness
    document_categories = {
        "Resume",
        "NOC",
        "Academic Transcript",
        "Marksheet",
        "Degree / Provisional Certificate",
        "Identity Proof",
        "Experience / Internship Certificate",
    }
    visual_categories = {"Bottle", "Monitor", "Fire Extinguisher"}

    for category in document_categories:
        requirement = next(row for row in harness.rows if row[1] == category)
        allowed = val_service.get_allowed_extensions(
            Requirement(name=requirement[1], allowed_extensions=requirement[2])
        )
        if extension not in allowed:
            continue
        visual_calls_before = len(harness.state["visual_targets"])
        _, result, details = harness.run(category, extension)
        assert result.decision == "matched"
        assert details["visual_validation"] is None
        assert len(harness.state["visual_targets"]) == visual_calls_before

    for category in visual_categories:
        requirement = next(row for row in harness.rows if row[1] == category)
        assert val_service.get_allowed_extensions(
            Requirement(name=requirement[1], allowed_extensions=requirement[2])
        ) == [".jpg", ".jpeg"]
        visual_calls_before = len(harness.state["visual_targets"])
        _, result, details = harness.run(category, extension)
        assert result.decision == "matched"
        assert details["visual_validation"]["visual_status"] == "evaluated"
        assert details["content_validation"] is None
        assert harness.state["visual_targets"][visual_calls_before:] == [category]


@pytest.mark.parametrize(
    "category",
    ["Bottle", "Monitor", "Fire Extinguisher"],
)
def test_visual_route_rejects_disallowed_image_extension(
    validation_harness,
    category,
):
    visual_calls_before = len(validation_harness.state["visual_targets"])
    _, result, details = validation_harness.run(category, ".png")

    assert result.decision == "invalid"
    assert details["visual_validation"] is None
    assert len(validation_harness.state["visual_targets"]) == visual_calls_before


@pytest.mark.parametrize("category", ["Bottle", "Monitor", "Fire Extinguisher"])
@pytest.mark.parametrize(
    ("extension", "expected_decision", "visual_evaluated"),
    [
        (".JPG", "matched", True),
        (".PNG", "invalid", False),
    ],
)
def test_visual_route_normalizes_extension_case(
    validation_harness,
    category,
    extension,
    expected_decision,
    visual_evaluated,
):
    visual_calls_before = len(validation_harness.state["visual_targets"])
    _, result, details = validation_harness.run(category, extension)

    assert result.decision == expected_decision
    assert (details["visual_validation"] is not None) is visual_evaluated
    assert (
        len(validation_harness.state["visual_targets"]) - visual_calls_before
        == int(visual_evaluated)
    )


@pytest.mark.parametrize("content_category", [None, "Resume"])
def test_noc_filename_requires_matching_content(
    validation_harness,
    content_category,
):
    _, result, details = validation_harness.run(
        "NOC",
        ".pdf",
        content_category=content_category,
    )

    assert result.decision == "needs_review"
    assert result.detected_type is None
    assert details["content_validation"]["executed"] is True


def test_noc_rejects_png_from_live_allowlist(validation_harness):
    _, result, _ = validation_harness.run(
        "NOC",
        ".png",
        content_category=None,
    )

    assert result.decision == "invalid"


@pytest.mark.parametrize(
    "allowed_extensions",
    [
        "{malformed",
        "{}",
        "[]",
        "[null]",
        '[".pdf", null]',
        '[""]',
        '["/"]',
        '[".pdf", "not an extension"]',
    ],
)
def test_unusable_requirement_allowlist_stays_in_review(
    validation_harness,
    allowed_extensions,
):
    harness = validation_harness
    with Session(harness.engine) as session:
        requirement = session.exec(
            select(Requirement).where(Requirement.name == "NOC")
        ).one()
        requirement.allowed_extensions = allowed_extensions
        session.add(requirement)
        session.commit()

    _, result, details = harness.run("NOC", ".pdf")

    assert result.decision == "needs_review"
    assert "No valid extension allowlist" in details["reason"]


def test_valid_noc_allowlist_still_matches(validation_harness):
    _, result, _ = validation_harness.run("NOC", ".pdf")

    assert result.decision == "matched"


def test_malformed_noc_allowlist_does_not_affect_other_requirements(
    validation_harness,
):
    harness = validation_harness
    with Session(harness.engine) as session:
        requirement = session.exec(
            select(Requirement).where(Requirement.name == "NOC")
        ).one()
        requirement.allowed_extensions = "{malformed"
        session.add(requirement)
        session.commit()

    _, result, details = harness.run("Bottle", ".jpg")

    assert result.decision == "matched"
    assert details["visual_validation"]["visual_status"] == "evaluated"


@pytest.fixture
def api_harness(tmp_path, monkeypatch):
    test_engine = create_engine(
        f"sqlite:///{tmp_path / 'stage4_upload.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(test_engine)
    _seed_test_requirements(test_engine)

    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "stage4_upload.db")
    monkeypatch.setattr(val_service, "engine", test_engine)
    monkeypatch.setattr(main, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main, "validate_uploaded_file", lambda *args: None)

    def no_visual_model(app):
        app.state.visual_encoder_initialized = True
        app.state.visual_encoder = None

    monkeypatch.setattr(main, "_initialize_visual_encoder", no_visual_model)
    with TestClient(main.app) as client:
        yield SimpleNamespace(client=client, engine=test_engine, upload_dir=upload_dir)
    test_engine.dispose()


def _signature_fixture(extension: str) -> bytes:
    if extension == ".pdf":
        return b"%PDF-1.4\nsynthetic PDF signature"
    if extension == ".doc":
        return bytes.fromhex("D0CF11E0A1B11AE1") + b"synthetic legacy document"
    if extension == ".docx":
        contents = io.BytesIO()
        Document().save(contents)
        return contents.getvalue()
    contents = io.BytesIO()
    image = Image.new("RGB", (20, 20), "white")
    image.save(contents, format="PNG" if extension == ".png" else "JPEG")
    return contents.getvalue()


def test_upload_accepts_configured_global_formats_case_insensitively(api_harness):
    with Session(api_harness.engine) as session:
        expected = main.get_allowed_extensions(session)
    assert expected == GLOBAL_UPLOAD_EXTENSIONS

    for extension in sorted(expected):
        filename = f"Synthetic{extension.upper()}"
        response = api_harness.client.post(
            "/upload",
            files={
                "file": (
                    filename,
                    _signature_fixture(extension),
                    "application/octet-stream",
                )
            },
        )
        assert response.status_code == 200, (extension, response.text)
        assert response.json()["extension"] == extension


def test_upload_rejects_unsupported_extensions_and_bad_signatures(api_harness):
    unsupported = api_harness.client.post(
        "/upload",
        files={"file": ("Synthetic.gif", b"GIF89a", "image/gif")},
    )
    assert unsupported.status_code == 400
    assert unsupported.json()["detail"] == "Unsupported file format"

    mismatched = api_harness.client.post(
        "/upload",
        files={"file": ("Synthetic.png", _signature_fixture(".jpg"), "image/png")},
    )
    assert mismatched.status_code == 400
    assert mismatched.json()["detail"] == (
        "File content does not match the selected format"
    )


@pytest.mark.parametrize(
    ("category", "filename", "extension"),
    [
        ("NOC", "NOC.png", ".png"),
        ("Marksheet", "Marksheet.docx", ".docx"),
    ],
)
def test_direct_api_disallowed_extension_with_matching_content_requires_review(
    api_harness,
    monkeypatch,
    category,
    filename,
    extension,
):
    monkeypatch.setattr(main, "validate_uploaded_file", val_service.validate_uploaded_file)
    monkeypatch.setattr(
        val_service,
        "read_document",
        lambda path: {
            "status": "ok",
            "text": "Synthetic category content.",
            "characters": 26,
            "word_count": 3,
            "source_format": extension.lstrip("."),
            "method": "synthetic_test",
            "ocr_used": False,
            "warnings": [],
            "pages": [],
            "error": None,
        },
    )
    monkeypatch.setattr(
        val_service,
        "classify_document_content",
        lambda text, requirement_names: {
            "content_detected_type": category,
            "content_suggested_type": category,
            "content_method": "content_hybrid",
            "content_similarity": 0.9,
            "ambiguity_margin": 0.2,
            "matched_cues": ["synthetic_test"],
            "matches": [{"category": category, "similarity": 0.9}],
            "reason": "Synthetic content agrees with the filename category.",
        },
    )
    monkeypatch.setattr(
        val_service,
        "get_schema_lookup_status",
        lambda name: {"eligible_for_evaluation": False, "status": "draft"},
    )

    response = api_harness.client.post(
        "/upload",
        files={
            "file": (
                filename,
                _signature_fixture(extension),
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 200

    file_id = response.json()["file_id"]
    with Session(api_harness.engine) as session:
        uploaded = session.get(UploadedFile, file_id)
        result = session.exec(
            select(ValResult).where(ValResult.file_id == file_id)
        ).one()
    assert uploaded.status == "needs_review"
    assert result.decision == "needs_review"
    assert result.detected_type == category


def test_frontend_filter_matches_configured_requirement_union(monkeypatch):
    source_path = Path(__file__).resolve().parents[1] / "frontend.py"
    syntax = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in syntax.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_allowed_extensions"
    )
    frontend_rows = [
        {"allowed_extensions": allowed_extensions}
        for _, _, allowed_extensions in _test_requirement_rows()
    ]
    namespace = {
        "json": json,
        "read_db": lambda query: frontend_rows,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"),
        namespace,
    )

    assert set(namespace["get_allowed_extensions"]()) == {
        extension.removeprefix(".") for extension in GLOBAL_UPLOAD_EXTENSIONS
    }


class _EqualEmbeddingModel:
    def encode(self, texts, convert_to_tensor=True, normalize_embeddings=True):
        if isinstance(texts, str):
            return torch.tensor([1.0, 0.0, 0.0, 0.0])
        return torch.tensor([[1.0, 0.0, 0.0, 0.0] for _ in texts])


@pytest.mark.parametrize(
    ("category", "extension", "text"),
    [
        (
            "Resume",
            ".png",
            "Resume Contact: synthetic@example.invalid Work Experience: Analyst "
            "Education: Example University Skills: Python Projects: Demo",
        ),
        (
            "Marksheet",
            ".png",
            "Marksheet Statement of Marks Subject: Mathematics Marks Obtained 87 "
            "Maximum Marks 100 Result: Pass",
        ),
        (
            "Identity Proof",
            ".jpg",
            "Student Identity Card University Name: Synthetic Student Date of Birth "
            "2000 Student ID DEMO-001 Programme: Example",
        ),
    ],
)
def test_synthetic_image_document_ocr_and_content_classification(
    tmp_path,
    monkeypatch,
    category,
    extension,
    text,
):
    image_path = tmp_path / f"synthetic_{category.replace(' ', '_')}{extension}"
    Image.new("RGB", (640, 240), "white").save(
        image_path,
        format="PNG" if extension == ".png" else "JPEG",
    )
    monkeypatch.setattr(
        "services.ocr.ocr_image",
        lambda image: OCRResult(text, 93.0, (92.0, 94.0)),
    )
    monkeypatch.setattr(content_match, "get_model", lambda: _EqualEmbeddingModel())
    content_match.get_content_category_embeddings.cache_clear()

    try:
        extraction = read_document(str(image_path))
        classification = content_match.classify_document_content(
            extraction["text"],
            list(CONTENT_CATEGORIES),
        )
    finally:
        content_match.get_content_category_embeddings.cache_clear()

    assert extraction["status"] == "ok"
    assert extraction["method"] == "ocr"
    assert extraction["ocr_used"] is True
    assert extraction["ocr_confidence"] == 93.0
    assert classification["content_detected_type"] == category


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract binary not installed")
@pytest.mark.parametrize(
    ("category", "extension", "text"),
    [
        (
            "Resume",
            ".png",
            "RESUME\nWORK EXPERIENCE: ANALYST\nEDUCATION: EXAMPLE UNIVERSITY\n"
            "SKILLS: PYTHON\nPROJECTS: DEMO\nsynthetic@example.invalid",
        ),
        (
            "Marksheet",
            ".png",
            "MARKSHEET\nSTATEMENT OF MARKS\nSUBJECT: MATHEMATICS\n"
            "MARKS OBTAINED: 87\nTOTAL MARKS: 100\nRESULT: PASS",
        ),
        (
            "Identity Proof",
            ".jpg",
            "STUDENT IDENTITY CARD\nEXAMPLE UNIVERSITY\n"
            "NAME: SYNTHETIC STUDENT\nDATE OF BIRTH: 2000\n"
            "STUDENT ID: DEMO 001\nPROGRAMME: EXAMPLE",
        ),
    ],
)
def test_real_tesseract_synthetic_document_scans(
    tmp_path,
    monkeypatch,
    category,
    extension,
    text,
):
    row = next(item for item in _test_requirement_rows() if item[1] == category)
    assert extension in val_service.get_allowed_extensions(
        Requirement(name=row[1], allowed_extensions=row[2])
    )

    image_path = tmp_path / f"synthetic_scan{extension}"
    image = Image.new("RGB", (1800, 700), "white")
    ImageDraw.Draw(image).multiline_text(
        (60, 60),
        text,
        fill="black",
        font=ImageFont.load_default(size=56),
        spacing=30,
    )
    image.save(image_path, format="PNG" if extension == ".png" else "JPEG", quality=95)

    monkeypatch.setattr(content_match, "get_model", lambda: _EqualEmbeddingModel())
    content_match.get_content_category_embeddings.cache_clear()
    try:
        extraction = read_document(str(image_path))
        classification = content_match.classify_document_content(
            extraction["text"],
            list(CONTENT_CATEGORIES),
        )
    finally:
        content_match.get_content_category_embeddings.cache_clear()

    assert extraction["status"] == "ok", extraction
    assert extraction["ocr_used"] is True
    assert extraction["text"]
    assert classification["content_detected_type"] == category
