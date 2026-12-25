import json
from types import SimpleNamespace

import pytest
import torch
from sqlmodel import Session, SQLModel, create_engine

from models import Requirement
from services.text_embedding_service import (
    EMBEDDING_DIMENSION,
    MODEL_ID,
    MODEL_REVISION,
    PROMPT_TEMPLATES,
    PROMPT_TEMPLATE_VERSION,
    TOKENIZATION_METADATA,
    TextEmbeddingCache,
    get_visual_only_requirements,
)
from services.visual_match_service import VisualMatchService


def _entry(name, embedding=None, revision=MODEL_REVISION, model_id=MODEL_ID):
    if embedding is None:
        embedding = [0.0] * EMBEDDING_DIMENSION
        embedding[0] = 1.0
    return {
        "requirement_name": name,
        "embedding": embedding,
        "model_id": model_id,
        "revision": revision,
        "dimension": EMBEDDING_DIMENSION,
        "prompt_template": PROMPT_TEMPLATES[name],
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "tokenization": dict(TOKENIZATION_METADATA),
        "generated_at": "2026-01-01T00:00:00+00:00",
    }


def _cache(tmp_path, entries):
    cache = TextEmbeddingCache(tmp_path)
    cache.save(entries)
    return cache


def _mock_encoder(embedding=None, model_id=MODEL_ID, revision=MODEL_REVISION, dimension=768):
    if embedding is None:
        embedding = torch.zeros(768)
        embedding[0] = 1.0

    class Encoder:
        def encode(self, image):
            return SimpleNamespace(
                embedding=embedding,
                metadata={
                    "model_id": model_id,
                    "revision": revision,
                    "dimension": dimension,
                    "normalized": True,
                },
            )

    return Encoder()


def test_dynamic_visual_identification_excludes_mixed_document_categories():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([
            Requirement(name="Bottle", allowed_extensions=json.dumps([".jpg", ".jpeg"])),
            Requirement(name="Monitor", allowed_extensions=json.dumps([".png"])),
            Requirement(name="Resume", allowed_extensions=json.dumps([".pdf", ".jpg", ".png"])),
            Requirement(name="Marksheet", allowed_extensions=json.dumps([".pdf", ".jpg"])),
            Requirement(name="Identity Proof", allowed_extensions=json.dumps([".pdf", ".jpg"])),
            Requirement(name="NOC", allowed_extensions=json.dumps([".pdf", ".docx"])),
        ])
        session.commit()
        assert get_visual_only_requirements(session) == ["Bottle", "Monitor"]


def test_similarity_ranking_is_descending(tmp_path):
    bottle = [0.0] * EMBEDDING_DIMENSION
    monitor = [0.0] * EMBEDDING_DIMENSION
    bottle[0] = 1.0
    monitor[1] = 1.0
    _cache(tmp_path, {
        "Bottle": _entry("Bottle", bottle),
        "Monitor": _entry("Monitor", monitor),
    })
    image = torch.zeros(768)
    image[0] = 1.0

    result = VisualMatchService(_mock_encoder(image), tmp_path).evaluate(
        "image.jpg",
        ["Bottle", "Monitor"],
    )

    assert result["visual_executed"] is True
    assert result["visual_status"] == "evaluated"
    assert result["visual_detected_type"] is None
    assert [match["requirement_name"] for match in result["visual_matches"]] == ["Bottle", "Monitor"]
    assert result["visual_matches"][0]["similarity"] == pytest.approx(1.0)
    assert result["visual_matches"][1]["similarity"] == pytest.approx(0.0)
    assert result["visual_similarity"] == pytest.approx(1.0)
    assert result["visual_top1_top2_margin"] == pytest.approx(1.0)


def test_missing_target_embedding_prevents_ranking(tmp_path):
    _cache(tmp_path, {"Monitor": _entry("Monitor")})

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle", "Monitor"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "missing_requirement_embedding"
    assert result["visual_matches"] == []


def test_missing_non_target_embedding_prevents_ranking(tmp_path):
    _cache(tmp_path, {"Bottle": _entry("Bottle")})

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle", "Monitor"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "missing_requirement_embedding"
    assert result["visual_matches"] == []


def test_malformed_non_target_embedding_prevents_ranking(tmp_path):
    malformed = [0.0] * (EMBEDDING_DIMENSION - 1)
    _cache(tmp_path, {
        "Bottle": _entry("Bottle"),
        "Monitor": _entry("Monitor", malformed),
    })

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle", "Monitor"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "embedding_dimension_mismatch"
    assert result["visual_matches"] == []


def test_stale_non_target_prompt_metadata_prevents_ranking(tmp_path):
    stale_monitor = _entry("Monitor")
    stale_monitor["prompt_template"] = "a photo of a Monitor."
    stale_monitor["prompt_template_version"] = "v1"
    _cache(tmp_path, {
        "Bottle": _entry("Bottle"),
        "Monitor": stale_monitor,
    })

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle", "Monitor"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "stale_prompt_version"
    assert result["visual_matches"] == []


def test_exact_revision_mismatch_returns_structured_failure(tmp_path):
    _cache(tmp_path, {"Bottle": _entry("Bottle")})
    result = VisualMatchService(
        _mock_encoder(revision="old-revision"),
        tmp_path,
    ).evaluate("image.jpg", ["Bottle"], "Bottle")

    assert result["visual_executed"] is False
    assert result["visual_status"] == "stale_model_revision"
    assert result["visual_matches"] == []


def test_dimension_mismatch_is_rejected(tmp_path):
    _cache(tmp_path, {"Bottle": _entry("Bottle")})
    result = VisualMatchService(
        _mock_encoder(dimension=512),
        tmp_path,
    ).evaluate("image.jpg", ["Bottle"], "Bottle")

    assert result["visual_executed"] is False
    assert result["visual_status"] == "embedding_dimension_mismatch"


def test_text_cache_revision_mismatch_is_rejected(tmp_path):
    _cache(tmp_path, {"Bottle": _entry("Bottle", revision="old-revision")})
    result = VisualMatchService(
        _mock_encoder(),
        tmp_path,
    ).evaluate("image.jpg", ["Bottle"], "Bottle")

    assert result["visual_executed"] is False
    assert result["visual_status"] == "stale_model_revision"


def test_text_cache_dimension_mismatch_is_rejected(tmp_path):
    entry = _entry("Bottle")
    entry["dimension"] = 512
    _cache(tmp_path, {"Bottle": entry})
    result = VisualMatchService(
        _mock_encoder(),
        tmp_path,
    ).evaluate("image.jpg", ["Bottle"], "Bottle")

    assert result["visual_executed"] is False
    assert "dimension" in result["reason"].lower()


def test_stale_v1_prompt_entry_is_rejected(tmp_path):
    entry = _entry("Bottle")
    entry["prompt_template"] = "a photo of a Bottle."
    entry["prompt_template_version"] = "v1"
    _cache(tmp_path, {"Bottle": entry})

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "stale_prompt_version"


def test_legacy_cache_without_v2_metadata_is_rejected(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    cache.cache_dir.mkdir(parents=True, exist_ok=True)
    cache.cache_file.write_text(
        json.dumps({"cache_format_version": "1", "entries": {"Bottle": _entry("Bottle")}}),
        encoding="utf-8",
    )

    result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle"], "Bottle"
    )

    assert result["visual_executed"] is False
    assert result["visual_status"] == "stale_prompt_version"


def test_missing_model_and_cache_are_reported(tmp_path):
    model_result = VisualMatchService(None, tmp_path).evaluate(
        "image.jpg", ["Bottle"], "Bottle"
    )
    assert model_result["visual_status"] == "missing_vision_model"

    cache_result = VisualMatchService(_mock_encoder(), tmp_path).evaluate(
        "image.jpg", ["Bottle"], "Bottle"
    )
    assert cache_result["visual_status"] == "missing_text_cache"


def test_missing_requirement_embedding_is_reported(tmp_path):
    _cache(tmp_path, {})
    result = VisualMatchService(
        _mock_encoder(),
        tmp_path,
    ).evaluate("image.jpg", ["Bottle"], "Bottle")
    assert result["visual_status"] == "missing_requirement_embedding"
    assert result["visual_executed"] is False


def test_invalid_and_non_finite_image_embeddings_are_rejected(tmp_path):
    _cache(tmp_path, {"Bottle": _entry("Bottle")})

    class InvalidEncoder:
        def encode(self, image):
            raise TypeError("invalid image")

    invalid = VisualMatchService(InvalidEncoder(), tmp_path).evaluate(
        "bad.jpg", ["Bottle"], "Bottle"
    )
    assert invalid["visual_status"] == "invalid_image"

    nonfinite = torch.full((768,), float("nan"))
    result = VisualMatchService(_mock_encoder(nonfinite), tmp_path).evaluate(
        "image.jpg", ["Bottle"], "Bottle"
    )
    assert result["visual_status"] == "non_finite_embedding"


def test_ambiguous_scores_are_not_forced_to_a_detected_type(tmp_path):
    vector = [0.0] * EMBEDDING_DIMENSION
    vector[0] = 1.0
    tie = [0.0] * EMBEDDING_DIMENSION
    tie[0] = 1.0
    _cache(tmp_path, {
        "Bottle": _entry("Bottle", vector),
        "Monitor": _entry("Monitor", tie),
    })
    result = VisualMatchService(_mock_encoder(torch.tensor(vector)), tmp_path).evaluate(
        "image.jpg", ["Bottle", "Monitor"]
    )
    assert result["visual_status"] == "evaluated"
    assert result["visual_detected_type"] is None
    assert result["visual_matches"][0]["similarity"] == pytest.approx(
        result["visual_matches"][1]["similarity"]
    )


@pytest.mark.parametrize(
    ("requirement_name", "extension"),
    [
        ("Resume", ".jpg"),
        ("Marksheet", ".jpg"),
        ("Identity Proof", ".jpg"),
    ],
)
def test_document_categories_with_images_remain_document_routes(requirement_name, extension):
    requirement = Requirement(
        name=requirement_name,
        allowed_extensions=json.dumps([".pdf", extension]),
    )
    from services.text_embedding_service import is_visual_only_requirement
    assert is_visual_only_requirement(requirement) is False


@pytest.mark.parametrize("extension", [".pdf", ".docx"])
def test_noc_document_formats_remain_document_routes(extension):
    requirement = Requirement(
        name="NOC",
        allowed_extensions=json.dumps([extension]),
    )
    from services.text_embedding_service import is_visual_only_requirement
    assert is_visual_only_requirement(requirement) is False
