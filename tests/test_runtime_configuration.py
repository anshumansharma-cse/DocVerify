import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel, Session, select

import database
import main
import settings
from models import Requirement, UploadedFile, ValResult
from services import val_service
from services.text_embedding_service import (
    TextEmbeddingCache,
    get_default_cache_dir,
    has_current_production_cache_metadata,
)


def _reset_visual_state():
    for attribute in ("visual_encoder_initialized", "visual_encoder"):
        if hasattr(main.app.state, attribute):
            delattr(main.app.state, attribute)


def _local_visual_artifacts_available():
    if not (settings.VISUAL_MODEL_DIR / "model.safetensors").is_file():
        return False
    try:
        cache_data = TextEmbeddingCache().load()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False
    return has_current_production_cache_metadata(cache_data) and set(
        cache_data.get("entries", {})
    ) >= {"Bottle", "Monitor", "Fire Extinguisher"}


def test_runtime_paths_resolve_to_existing_local_artifacts():
    assert settings.VISUAL_MODEL_DIR == (
        settings.BASE_DIR
        / "experiments"
        / "siglip_vision_extraction"
        / "artifacts"
        / "vision_encoder"
    )
    if not _local_visual_artifacts_available():
        pytest.skip("prepared local SigLIP model and text cache are unavailable")
    assert settings.VISUAL_MODEL_DIR.is_dir()
    cache = TextEmbeddingCache()
    assert cache.cache_dir == get_default_cache_dir()
    cache_data = cache.load()
    assert has_current_production_cache_metadata(cache_data)
    assert set(cache_data["entries"]) >= {
        "Bottle",
        "Monitor",
        "Fire Extinguisher",
    }


def test_application_startup_loads_existing_local_vision_artifact(
    monkeypatch,
    tmp_path,
):
    if not _local_visual_artifacts_available():
        pytest.skip("prepared local SigLIP model and text cache are unavailable")
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "fail_interrupted_uploads", lambda: None)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", settings.VISUAL_MODEL_DIR)
    _reset_visual_state()
    try:
        with TestClient(main.app) as client:
            assert client.get("/health").status_code == 200
            encoder = main.app.state.visual_encoder
            assert encoder is not None
            assert encoder.model_dir == settings.VISUAL_MODEL_DIR
    finally:
        _reset_visual_state()


def test_missing_model_path_keeps_api_available_without_visual_encoder(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "fail_interrupted_uploads", lambda: None)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", tmp_path / "missing-model")
    _reset_visual_state()
    try:
        with TestClient(main.app) as client:
            assert client.get("/health").status_code == 200
            assert main.app.state.visual_encoder is None
    finally:
        _reset_visual_state()


def test_real_uploads_route_visual_only_images_and_persist_inference(
    monkeypatch,
    tmp_path,
):
    if not _local_visual_artifacts_available():
        pytest.skip("prepared local SigLIP model and text cache are unavailable")
    test_db = tmp_path / "runtime-upload.db"
    test_engine = database.create_engine(
        f"sqlite:///{test_db}",
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "DB_PATH", test_db)
    monkeypatch.setattr(val_service, "engine", test_engine)
    monkeypatch.setattr(main, "init_db", database.init_db)
    monkeypatch.setattr(main, "fail_interrupted_uploads", lambda: None)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", settings.VISUAL_MODEL_DIR)
    SQLModel.metadata.create_all(test_engine)

    with Session(test_engine) as session:
        session.add_all(
            [
                Requirement(name="Bottle", allowed_extensions='[".jpg", ".jpeg"]'),
                Requirement(name="Monitor", allowed_extensions='[".jpg", ".jpeg"]'),
                Requirement(
                    name="Fire Extinguisher",
                    allowed_extensions='[".jpg", ".jpeg"]',
                ),
            ]
        )
        session.commit()

    route_targets = {
        "runtime-bottle.jpg": "Bottle",
        "runtime-monitor.jpg": "Monitor",
        "runtime-fire-extinguisher.jpg": "Fire Extinguisher",
    }
    expected_decisions = {
        "Bottle": "needs_review",
        "Monitor": "matched",
            "Fire Extinguisher": "matched",
    }

    def resolve_filename(filename, requirement_names):
        assert {"Bottle", "Monitor", "Fire Extinguisher"}.issubset(
            set(requirement_names)
        )
        target = route_targets[Path(filename).name]
        return {
            "detected_type": target,
            "suggested_type": target,
            "best_similarity": 0.9,
            "decision": "matched",
            "matches": [{"category": target, "similarity": 0.9}],
            "reason": "Test filename routing to configured image-only category.",
        }

    monkeypatch.setattr(
        val_service,
        "match_filename_semantically",
        resolve_filename,
    )
    _reset_visual_state()
    try:
        with TestClient(main.app) as client:
            assert main.app.state.visual_encoder is not None
            for filename, target in route_targets.items():
                source_name = {
                    "Bottle": "bottle.jpg",
                    "Monitor": "monitor.jpg",
                    "Fire Extinguisher": "fire_extinguisher.jpg",
                }[target]
                image_bytes = (
                    settings.BASE_DIR
                    / "tests"
                    / "fixtures"
                    / "visual"
                    / source_name
                ).read_bytes()
                response = client.post(
                    "/upload",
                    files={"file": (filename, image_bytes, "image/jpeg")},
                )
                assert response.status_code == 200
                file_id = response.json()["file_id"]
                with Session(test_engine) as session:
                    uploaded = session.get(UploadedFile, file_id)
                    result = session.exec(
                        select(ValResult).where(ValResult.file_id == file_id)
                    ).one()
                assert uploaded is not None
                assert uploaded.status == result.decision
                details = json.loads(result.reasons)
                visual = details["visual_validation"]
                assert visual["visual_executed"] is True
                assert visual["visual_status"] == "evaluated"
                assert visual["visual_model_id"] == "google/siglip2-base-patch16-224"
                assert visual["visual_model_revision"] == (
                    "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
                )
                assert visual["visual_matches"][0]["requirement_name"] == target
                assert visual["visual_matches"][0]["similarity"] is not None
                assert result.decision == expected_decisions[target]
    finally:
        _reset_visual_state()
