import json
from types import SimpleNamespace

import pytest
import torch
from sqlmodel import Session, SQLModel, create_engine

from models import Requirement
from services.text_embedding_service import (
    EMBEDDING_DIMENSION,
    PROMPT_TEMPLATES,
    PROMPT_TEMPLATE_VERSION,
    TOKENIZATION_METADATA,
    TOKENIZATION_VERSION,
    TextEmbeddingCache,
    TextEmbeddingService,
    get_visual_only_requirements,
    validate_embedding,
)


def _test_session():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    return engine


def _mock_entry(name="Bottle", cache=None, **overrides):
    entry = {
        "requirement_name": name,
        "embedding": [1.0 / EMBEDDING_DIMENSION**0.5] * EMBEDDING_DIMENSION,
        "model_id": "google/siglip2-base-patch16-224",
        "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "dimension": EMBEDDING_DIMENSION,
        "prompt_template": PROMPT_TEMPLATES[name],
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "tokenization": dict(TOKENIZATION_METADATA),
        "generated_at": "2026-01-01T00:00:00+00:00",
    }
    entry.update(overrides)
    return entry


def _prepare_service(service):
    def load_model():
        service.tokenizer = object()
        service.model = object()
        service.max_sequence_length = 64

    service.load_model = load_model
    return service


def test_reads_visual_only_requirements_and_excludes_documents():
    engine = _test_session()
    with Session(engine) as session:
        session.add(Requirement(name="Bottle", allowed_extensions=json.dumps([".jpg", ".png"])))
        session.add(Requirement(name="Monitor", allowed_extensions=json.dumps([".jpeg"])))
        session.add(Requirement(name="Resume", allowed_extensions=json.dumps([".pdf", ".jpg", ".png"])))
        session.add(Requirement(name="NOC", allowed_extensions=json.dumps([".pdf", ".docx"])))
        session.commit()
        assert get_visual_only_requirements(session) == ["Bottle", "Monitor"]


def test_generates_normalized_768_dimensional_embedding():
    embedding = validate_embedding(torch.ones(EMBEDDING_DIMENSION))
    assert embedding.shape == (EMBEDDING_DIMENSION,)
    assert torch.isfinite(embedding).all()
    assert torch.allclose(torch.linalg.vector_norm(embedding), torch.tensor(1.0), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("embedding", [
    torch.full((EMBEDDING_DIMENSION,), float("nan")),
    torch.full((EMBEDDING_DIMENSION,), float("inf")),
    torch.ones(EMBEDDING_DIMENSION - 1),
])
def test_rejects_invalid_embeddings(embedding):
    with pytest.raises(RuntimeError):
        validate_embedding(embedding)


def test_save_and_reload_cache(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    entry = _mock_entry()
    cache.save({"Bottle": entry})
    data = cache.load()
    assert data["entries"]["Bottle"] == entry
    assert data["cache_format_version"] == "2"
    assert data["prompt_template_version"] == "v2"
    assert data["prompt_templates"] == PROMPT_TEMPLATES
    assert data["tokenization"] == TOKENIZATION_METADATA


def test_reuses_unchanged_cached_embedding(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    cache.save({"Bottle": _mock_entry()})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))
    service.generate = lambda names: pytest.fail("unchanged cache should not generate")
    assert service.update_cache(["Bottle"])["Bottle"]["requirement_name"] == "Bottle"


def test_regenerates_when_requirement_name_changes(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    cache.save({"Bottle": _mock_entry("Bottle")})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))
    generated = _mock_entry("Monitor")
    service.generate = lambda names: {"Monitor": generated} if names == ["Monitor"] else {}
    entries = service.update_cache(["Monitor"])
    assert list(entries) == ["Monitor"]
    assert cache.load()["entries"]["Monitor"] == generated


@pytest.mark.parametrize("override", [
    {"revision": "different-revision"},
    {"prompt_template": "a photo of a Bottle.", "prompt_template_version": "v1"},
    {"prompt_template_version": "stale-version"},
    {"tokenization": {"version": TOKENIZATION_VERSION}},
])
def test_regenerates_for_model_or_prompt_change(tmp_path, override):
    cache = TextEmbeddingCache(tmp_path)
    cache.save({"Bottle": _mock_entry(**override)})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))
    generated = _mock_entry("Bottle")
    generated_names = []

    def generate(names):
        generated_names.extend(names)
        return {"Bottle": generated}

    service.generate = generate
    entries = service.update_cache(["Bottle"])
    assert entries == {"Bottle": generated}
    assert generated_names == ["Bottle"]


def test_empty_visual_requirement_list_removes_stale_entries(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    cache.save({"Bottle": _mock_entry("Bottle")})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))
    service.generate = lambda names: pytest.fail("empty list should not generate")
    assert service.update_cache([]) == {}
    assert cache.load()["entries"] == {}


def test_generation_failure_does_not_corrupt_existing_cache(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    original = _mock_entry("Bottle")
    cache.save({"Bottle": original})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))

    def fail(names):
        raise RuntimeError("model load failed")

    service.generate = fail
    with pytest.raises(RuntimeError, match="model load failed"):
        service.update_cache(["Monitor"])
    assert cache.load()["entries"] == {"Bottle": original}


def test_old_padding_entries_are_regenerated(tmp_path):
    cache = TextEmbeddingCache(tmp_path)
    stale_entry = _mock_entry("Bottle")
    stale_entry.pop("tokenization")
    cache.save({"Bottle": stale_entry})
    service = _prepare_service(TextEmbeddingService(cache_dir=tmp_path))
    regenerated = _mock_entry("Bottle")
    generated_names = []

    def generate(names):
        generated_names.extend(names)
        return {"Bottle": regenerated}

    service.generate = generate
    assert service.update_cache(["Bottle"])["Bottle"] == regenerated
    assert generated_names == ["Bottle"]


def test_generate_uses_left_fixed_length_padding_and_valid_eos():
    class Tokenizer:
        eos_token_id = 1
        padding_side = "left"

        def __call__(self, prompts, **kwargs):
            assert prompts == [PROMPT_TEMPLATES["Bottle"]]
            assert kwargs == {
                "padding": "max_length",
                "max_length": 64,
                "truncation": True,
                "return_attention_mask": True,
                "return_tensors": "pt",
            }
            input_ids = torch.zeros((1, 64), dtype=torch.long)
            input_ids[0, -1] = self.eos_token_id
            attention_mask = torch.zeros((1, 64), dtype=torch.long)
            attention_mask[0, -1] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class Model:
        def get_text_features(self, **inputs):
            assert inputs["input_ids"].shape == (1, 64)
            assert inputs["attention_mask"][0, -1] == 1
            feature = torch.zeros((1, EMBEDDING_DIMENSION))
            feature[0, 0] = 2
            return SimpleNamespace(pooler_output=feature)

    service = TextEmbeddingService()
    service.tokenizer = Tokenizer()
    service.model = Model()
    service.max_sequence_length = 64
    entry = service.generate(["Bottle"])["Bottle"]
    assert len(entry["embedding"]) == EMBEDDING_DIMENSION
    assert entry["prompt_template"] == PROMPT_TEMPLATES["Bottle"]
    assert entry["prompt_template_version"] == "v2"
    assert entry["tokenization"]["pooling_position"] == "final_eos"


def test_generates_all_three_recovered_v2_prompts_consistently():
    class Tokenizer:
        eos_token_id = 1
        padding_side = "left"

        def __call__(self, prompts, **kwargs):
            assert prompts == [
                PROMPT_TEMPLATES["Bottle"],
                "a photograph of a computer monitor, an electronic display screen.",
                "a photograph of a fire extinguisher, portable firefighting equipment.",
            ]
            assert kwargs["padding"] == "max_length"
            assert kwargs["max_length"] == 64
            input_ids = torch.zeros((3, 64), dtype=torch.long)
            input_ids[:, -1] = self.eos_token_id
            attention_mask = torch.zeros((3, 64), dtype=torch.long)
            attention_mask[:, -1] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class Model:
        def get_text_features(self, **inputs):
            return torch.eye(3, EMBEDDING_DIMENSION)

    service = TextEmbeddingService()
    service.tokenizer = Tokenizer()
    service.model = Model()
    service.max_sequence_length = 64
    entries = service.generate(["Bottle", "Monitor", "Fire Extinguisher"])

    assert set(entries) == {"Bottle", "Monitor", "Fire Extinguisher"}
    for name, entry in entries.items():
        assert entry["prompt_template"] == PROMPT_TEMPLATES[name]
        assert entry["prompt_template_version"] == "v2"
        assert len(entry["embedding"]) == EMBEDDING_DIMENSION
        assert torch.isfinite(torch.tensor(entry["embedding"])).all()
        assert torch.linalg.vector_norm(torch.tensor(entry["embedding"])) == 1


def test_generate_rejects_missing_final_eos():
    class Tokenizer:
        eos_token_id = 1
        padding_side = "left"

        def __call__(self, prompts, **kwargs):
            return {
                "input_ids": torch.zeros((1, 64), dtype=torch.long),
                "attention_mask": torch.ones((1, 64), dtype=torch.long),
            }

    service = TextEmbeddingService()
    service.tokenizer = Tokenizer()
    service.model = object()
    service.max_sequence_length = 64
    with pytest.raises(RuntimeError, match="place EOS"):
        service.generate(["Bottle"])
