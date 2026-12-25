"""Local-only inference service for the extracted SigLIP vision model."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel


logger = logging.getLogger(__name__)
MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
EMBEDDING_DIMENSION = 768


def select_inference_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class VisualEmbedding:
    embedding: torch.Tensor
    metadata: dict[str, Any]


class VisualEncoderService:
    """Load a local vision artifact once and encode individual images."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        device: str | torch.device | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError("The configured visual model directory does not exist.")

        self.device = torch.device(device) if device is not None else select_inference_device()
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_dir,
            local_files_only=True,
            backend="pil",
        )
        self.model = SiglipVisionModel.from_pretrained(
            self.model_dir,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()

        if self.model.config.hidden_size != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected a {EMBEDDING_DIMENSION}-dimensional vision model, "
                f"got {self.model.config.hidden_size}."
            )

    @staticmethod
    def _open_rgb_image(image: Image.Image | str | os.PathLike[str]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, (str, os.PathLike)):
            with Image.open(image) as opened_image:
                return opened_image.convert("RGB")
        raise TypeError("image must be a PIL image or a filesystem path.")

    def encode(self, image: Image.Image | str | os.PathLike[str]) -> VisualEmbedding:
        rgb_image = self._open_rgb_image(image)
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=torch.float32)

        with torch.inference_mode():
            outputs = self.model(pixel_values=pixel_values)
            pooled_output = outputs.pooler_output
            if pooled_output is None:
                raise RuntimeError("The standalone vision model returned no pooled output.")
            embedding = F.normalize(pooled_output, p=2, dim=-1)

        if embedding.shape != (1, EMBEDDING_DIMENSION):
            raise RuntimeError(
                f"Expected one embedding with shape (1, {EMBEDDING_DIMENSION}), "
                f"got {tuple(embedding.shape)}."
            )
        if not torch.isfinite(embedding).all():
            raise RuntimeError("The visual encoder produced non-finite embedding values.")
        norms = torch.linalg.vector_norm(embedding, ord=2, dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), rtol=1e-5, atol=1e-6):
            raise RuntimeError("The visual encoder failed to produce a unit-normalized embedding.")

        return VisualEmbedding(
            embedding=embedding[0],
            metadata={
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "dimension": EMBEDDING_DIMENSION,
                "device": str(self.device),
                "normalized": True,
            },
        )
