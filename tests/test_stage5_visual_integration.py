import json

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from models import Requirement, UploadedFile, ValResult
from services import val_service


def _visual_database(tmp_path, monkeypatch, filename="Bottle.jpg"):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'stage5_visual.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Requirement(name="Bottle", allowed_extensions='[".jpg", ".jpeg"]'),
                Requirement(name="Monitor", allowed_extensions='[".jpg", ".jpeg"]'),
                Requirement(name="Fire Extinguisher", allowed_extensions='[".jpg", ".jpeg"]'),
                Requirement(name="Resume", allowed_extensions='[".pdf", ".jpg"]'),
            ]
        )
        session.add(
            UploadedFile(
                id="visual-upload",
                original_filename=filename,
                stored_filename="visual-upload.jpg",
                extension=".jpg",
                storage_path=str(tmp_path / "Bottle.jpg"),
                status="uploaded",
            )
        )
        session.commit()
    image_path = tmp_path / filename
    image_path.write_bytes(b"mocked visual image")
    monkeypatch.setattr(val_service, "engine", engine)
    monkeypatch.setattr(
        val_service,
        "match_filename",
        lambda filename, requirement_names: (None, None),
    )
    monkeypatch.setattr(
        val_service,
        "find_filename_categories",
        lambda filename, requirement_names: set(),
    )
    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        lambda **kwargs: {
            "detected_type": "Bottle",
            "suggested_type": "Bottle",
            "best_similarity": 0.91,
            "decision": "matched",
            "matches": [{"category": "Bottle", "similarity": 0.91}],
            "reason": "Synthetic filename routing evidence.",
        },
    )
    monkeypatch.setattr(
        val_service,
        "read_document",
        lambda path: (_ for _ in ()).throw(
            AssertionError("visual-only upload must not invoke document extraction")
        ),
    )
    monkeypatch.setattr(
        val_service,
        "classify_document_content",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("visual-only upload must not classify document content")
        ),
    )
    return engine, image_path


def _result(engine):
    with Session(engine) as session:
        uploaded = session.get(UploadedFile, "visual-upload")
        results = session.exec(
            select(ValResult).where(ValResult.file_id == "visual-upload")
        ).all()
        return uploaded, results


def test_visual_only_pipeline_isolated_and_persists_one_authoritative_result(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)
    received = {}

    class VisualProbe:
        def __init__(self, visual_encoder):
            pass

        def evaluate(
            self,
            image,
            eligible_requirement_names,
            target_requirement_name=None,
        ):
            received.update(
                image=image,
                names=eligible_requirement_names,
                target=target_requirement_name,
            )
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_detected_type": None,
                "visual_matches": [
                    {"requirement_name": "Bottle", "similarity": 0.20},
                    {"requirement_name": "Monitor", "similarity": 0.10},
                ],
                "visual_similarity": 0.20,
                "reason": "Mocked cosine ranking.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )

    uploaded, results = _result(engine)
    assert uploaded.status == "matched"
    assert len(results) == 1
    result = results[0]
    assert result.decision == uploaded.status
    assert result.detected_type == "Bottle"
    assert result.confidence == 0.91
    assert received == {
        "image": image_path,
        "names": ["Bottle", "Monitor", "Fire Extinguisher"],
        "target": "Bottle",
    }
    details = json.loads(result.reasons)
    assert details["content_validation"] is None
    assert details["extraction"] is None
    assert details["visual_validation"]["visual_status"] == "evaluated"
    assert details["reconciliation"]["reason_code"] == (
        "visual_target_ranked_with_separation"
    )


def test_filename_bottle_with_fire_extinguisher_visual_winner_is_invalid(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(
        tmp_path,
        monkeypatch,
        filename="Anshuman_Bottle.jpg",
    )

    class VisualProbe:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_matches": [
                    {
                        "requirement_name": "Fire Extinguisher",
                        "similarity": 0.122333482,
                    },
                    {"requirement_name": "Bottle", "similarity": 0.052401356},
                    {"requirement_name": "Monitor", "similarity": 0.01},
                ],
                "visual_similarity": 0.122333482,
                "reason": "Mocked regression ranking.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )

    uploaded, results = _result(engine)
    assert uploaded.status == "invalid"
    assert results[0].decision == "invalid"
    assert results[0].detected_type == "Fire Extinguisher"
    details = json.loads(results[0].reasons)
    assert details["reconciliation"]["reason_code"] == (
        "different_visual_object_ranked_with_reliability_guards"
    )


def test_bottle_target_with_reliable_bottle_ranking_is_persisted_as_matched(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)

    class VisualProbe:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_matches": [
                    {"requirement_name": "Bottle", "similarity": 0.067283332},
                    {"requirement_name": "Monitor", "similarity": 0.033811614},
                    {"requirement_name": "Fire Extinguisher", "similarity": 0.01},
                ],
                "visual_similarity": 0.067283332,
                "reason": "Mocked observed Bottle ranking.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )

    uploaded, results = _result(engine)
    assert uploaded.status == "matched"
    assert len(results) == 1
    assert results[0].decision == uploaded.status
    assert results[0].detected_type == "Bottle"
    details = json.loads(results[0].reasons)
    assert details["extraction"] is None
    assert details["content_validation"] is None
    assert details["visual_validation"]["visual_matches"][0]["similarity"] == (
        0.067283332
    )
    assert details["reconciliation"]["reason_code"] == (
        "visual_target_ranked_with_separation"
    )


def test_bottle_target_below_similarity_floor_remains_under_review(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)

    class VisualProbe:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_matches": [
                    {"requirement_name": "Bottle", "similarity": 0.048461989},
                    {"requirement_name": "Monitor", "similarity": 0.025471233},
                    {"requirement_name": "Fire Extinguisher", "similarity": 0.01},
                ],
                "visual_similarity": 0.048461989,
                "reason": "Mocked low-score Bottle ranking.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )

    uploaded, results = _result(engine)
    assert uploaded.status == "needs_review"
    assert results[0].decision == uploaded.status
    assert results[0].detected_type is None
    details = json.loads(results[0].reasons)
    assert details["reconciliation"]["reason_code"] == "visual_similarity_weak"


def test_borderline_bottle_reference_preserves_candidate_but_remains_under_review(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)

    class VisualProbe:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            return {
                "visual_executed": True,
                "visual_status": "evaluated",
                "visual_matches": [
                    {
                        "requirement_name": "Bottle",
                        "similarity": 0.0449155792593956,
                    },
                    {
                        "requirement_name": "Monitor",
                        "similarity": 0.026473652571439743,
                    },
                    {
                        "requirement_name": "Fire Extinguisher",
                        "similarity": 0.004520643502473831,
                    },
                ],
                "visual_similarity": 0.0449155792593956,
                "visual_top1_top2_margin": 0.018441926687955856,
                "reason": "Mocked reference ranking.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", VisualProbe)
    val_service.validate_uploaded_file(
        "visual-upload",
        str(image_path),
        visual_encoder=object(),
    )

    uploaded, results = _result(engine)
    assert uploaded.status == "needs_review"
    assert results[0].decision == "needs_review"
    details = json.loads(results[0].reasons)
    assert details["visual_validation"]["visual_matches"][0] == {
        "requirement_name": "Bottle",
        "similarity": 0.0449155792593956,
    }
    assert details["reconciliation"]["reason_code"] == "visual_ranking_ambiguous"
    assert details["reason"] == (
        "Visual top-two cosine margin 0.018442 is below the provisional "
        "0.02 target-acceptance boundary."
    )


@pytest.mark.parametrize("status", ["missing_vision_model", "missing_text_cache"])
def test_missing_visual_model_or_cache_requires_review(
    tmp_path,
    monkeypatch,
    status,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)

    class UnavailableVisualProvider:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            return {
                "visual_executed": False,
                "visual_status": status,
                "visual_matches": [],
                "reason": f"{status} is unavailable.",
            }

    monkeypatch.setattr(val_service, "VisualMatchService", UnavailableVisualProvider)
    val_service.validate_uploaded_file("visual-upload", str(image_path))

    uploaded, results = _result(engine)
    assert uploaded.status == "needs_review"
    assert results[0].decision == "needs_review"
    assert json.loads(results[0].reasons)["reconciliation"]["reason_code"] == (
        "visual_evidence_unavailable"
    )


def test_visual_disallowed_extension_never_calls_siglip(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)
    with Session(engine) as session:
        upload = session.get(UploadedFile, "visual-upload")
        upload.extension = ".png"
        session.add(upload)
        session.commit()

    monkeypatch.setattr(
        val_service,
        "VisualMatchService",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("disallowed image extension must not invoke SigLIP")
        ),
    )
    val_service.validate_uploaded_file("visual-upload", str(image_path))

    uploaded, results = _result(engine)
    assert uploaded.status == "invalid"
    assert results[0].decision == "invalid"
    details = json.loads(results[0].reasons)
    assert details["visual_validation"] is None
    assert details["reconciliation"]["reason_code"] == (
        "visual_extension_disallowed"
    )


def test_unexpected_visual_provider_exception_persists_processing_failed(
    tmp_path,
    monkeypatch,
):
    engine, image_path = _visual_database(tmp_path, monkeypatch)

    class BrokenVisualProvider:
        def __init__(self, visual_encoder):
            pass

        def evaluate(self, **kwargs):
            raise KeyError("unexpected provider bug")

    monkeypatch.setattr(val_service, "VisualMatchService", BrokenVisualProvider)
    val_service.validate_uploaded_file("visual-upload", str(image_path))

    uploaded, results = _result(engine)
    assert uploaded.status == "processing_failed"
    assert results[0].decision == uploaded.status
    assert results[0].detected_type is None
    assert "internal processing error" in json.loads(results[0].reasons)["reason"]
