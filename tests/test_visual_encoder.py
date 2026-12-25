from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import main
import services.visual_encoder as visual_encoder


class _FakeProcessor:
    def __init__(self):
        self.images = []

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        self.images.append(images)
        assert images.mode == "RGB"
        return {"pixel_values": torch.zeros((1, 3, 224, 224))}


class _FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(hidden_size=768)
        self.eval_called = False
        self.forward_calls = 0
        self.grad_enabled = None

    def to(self, device):
        self.device = torch.device(device)
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, *, pixel_values):
        self.forward_calls += 1
        self.grad_enabled = torch.is_grad_enabled()
        pooled = torch.zeros((pixel_values.shape[0], 768))
        pooled[:, 0] = 3
        pooled[:, 1] = 4
        return SimpleNamespace(pooler_output=pooled)


@pytest.fixture
def fake_artifact(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "vision-artifact"
    artifact_dir.mkdir()
    processor = _FakeProcessor()
    model = _FakeModel()
    processor_calls = []
    model_calls = []

    def load_processor(*args, **kwargs):
        processor_calls.append((args, kwargs))
        return processor

    def load_model(*args, **kwargs):
        model_calls.append((args, kwargs))
        return model

    monkeypatch.setattr(visual_encoder.AutoImageProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(visual_encoder.SiglipVisionModel, "from_pretrained", load_model)
    return artifact_dir, processor, model, processor_calls, model_calls


def test_loads_valid_local_artifact_and_infers_normalized_embedding(fake_artifact):
    artifact_dir, processor, model, processor_calls, model_calls = fake_artifact
    service = visual_encoder.VisualEncoderService(artifact_dir, device="cpu")

    result = service.encode(Image.new("RGB", (40, 30), (10, 20, 30)))

    assert len(processor_calls) == len(model_calls) == 1
    assert processor_calls[0][1]["local_files_only"] is True
    assert model_calls[0][1]["local_files_only"] is True
    assert model.eval_called
    assert len(processor.images) == 1
    assert result.embedding.shape == (768,)
    assert torch.isfinite(result.embedding).all()
    assert torch.linalg.vector_norm(result.embedding).item() == pytest.approx(1.0)
    assert result.embedding[:2].tolist() == pytest.approx([0.6, 0.8])
    assert result.metadata["dimension"] == 768
    assert result.metadata["device"] == "cpu"
    assert result.metadata["normalized"] is True
    assert model.grad_enabled is False


def test_accepts_image_path_and_converts_to_rgb(fake_artifact, tmp_path):
    artifact_dir, processor, _, _, _ = fake_artifact
    image_path = tmp_path / "grayscale.png"
    Image.new("L", (24, 24), 120).save(image_path)
    service = visual_encoder.VisualEncoderService(artifact_dir, device="cpu")

    result = service.encode(image_path)

    assert processor.images[0].mode == "RGB"
    assert result.embedding.shape == (768,)


def test_missing_model_directory_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="configured visual model directory"):
        visual_encoder.VisualEncoderService(tmp_path / "missing")


def test_corrupt_local_artifact_fails_instead_of_downloading(fake_artifact, monkeypatch):
    artifact_dir, _, _, _, _ = fake_artifact

    def fail_to_load(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("invalid local processor configuration")

    monkeypatch.setattr(visual_encoder.AutoImageProcessor, "from_pretrained", fail_to_load)
    with pytest.raises(OSError, match="invalid local processor configuration"):
        visual_encoder.VisualEncoderService(artifact_dir, device="cpu")


def test_model_is_loaded_once_for_repeated_inference(fake_artifact):
    artifact_dir, _, model, _, model_calls = fake_artifact
    service = visual_encoder.VisualEncoderService(artifact_dir, device="cpu")
    image = Image.new("RGB", (32, 32), "white")

    service.encode(image)
    service.encode(image)

    assert len(model_calls) == 1
    assert model.forward_calls == 2


def test_device_selection_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(visual_encoder.torch.cuda, "is_available", lambda: False)
    mps = getattr(visual_encoder.torch.backends, "mps", None)
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: False)

    assert visual_encoder.select_inference_device() == torch.device("cpu")


def test_device_selection_prefers_cuda(monkeypatch):
    monkeypatch.setattr(visual_encoder.torch.cuda, "is_available", lambda: True)
    assert visual_encoder.select_inference_device() == torch.device("cuda")


def test_device_selection_uses_mps_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(visual_encoder.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        visual_encoder.torch.backends,
        "mps",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    assert visual_encoder.select_inference_device() == torch.device("mps")


def _reset_visual_lifespan_state():
    for attribute in ("visual_encoder_initialized", "visual_encoder"):
        if hasattr(main.app.state, attribute):
            delattr(main.app.state, attribute)


@pytest.fixture(autouse=True)
def isolate_visual_encoder_app_state():
    _reset_visual_lifespan_state()
    yield
    _reset_visual_lifespan_state()


def _mock_application_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "fail_interrupted_uploads", lambda: None)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    _reset_visual_lifespan_state()


def test_missing_optional_model_does_not_block_api_startup(monkeypatch, tmp_path, caplog):
    _mock_application_startup(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", tmp_path / "not-installed")

    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        assert main.app.state.visual_encoder is None

    assert "API will continue without visual inference" in caplog.text


def test_corrupt_optional_model_does_not_block_api_startup(monkeypatch, tmp_path, caplog):
    _mock_application_startup(monkeypatch, tmp_path)
    model_dir = tmp_path / "corrupt-model"
    model_dir.mkdir()
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", model_dir)

    def fail_to_load(_model_dir):
        raise OSError("corrupt local artifact")

    monkeypatch.setattr(main, "VisualEncoderService", fail_to_load)
    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        assert main.app.state.visual_encoder is None

    assert "Could not load the optional SigLIP vision encoder" in caplog.text


def test_lifespan_loads_model_once_for_multiple_requests(monkeypatch, tmp_path):
    _mock_application_startup(monkeypatch, tmp_path)
    model_dir = tmp_path / "valid-model"
    model_dir.mkdir()
    monkeypatch.setattr(main, "VISUAL_MODEL_DIR", model_dir)
    instances = []

    class _Loaded:
        def __init__(self, path):
            instances.append(path)

    monkeypatch.setattr(main, "VisualEncoderService", _Loaded)
    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/").status_code == 200
        assert main.app.state.visual_encoder is not None

    assert instances == [model_dir]
