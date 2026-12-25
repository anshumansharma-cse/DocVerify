"""Visual routing and SigLIP similarity evidence generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import torch

from services.text_embedding_service import (
    EMBEDDING_DIMENSION,
    MODEL_ID,
    MODEL_REVISION,
    TextEmbeddingCache,
    has_current_prompt_metadata,
    has_current_production_cache_metadata,
)


def visual_result(
    *,
    visual_executed: bool,
    visual_status: str,
    visual_matches: list[dict[str, Any]] | None = None,
    visual_similarity: float | None = None,
    visual_top1_top2_margin: float | None = None,
    visual_model_id: str | None = None,
    visual_model_revision: str | None = None,
    embedding_dimension: int = EMBEDDING_DIMENSION,
    reason: str,
) -> dict[str, Any]:
    return {
        "visual_executed": visual_executed,
        "visual_status": visual_status,
        "visual_detected_type": None,
        "visual_matches": visual_matches or [],
        "visual_similarity": visual_similarity,
        "visual_top1_top2_margin": visual_top1_top2_margin,
        "visual_model_id": visual_model_id,
        "visual_model_revision": visual_model_revision,
        "embedding_dimension": embedding_dimension,
        "reason": reason,
    }


class VisualMatchService:
    """Compare one image against cached text embeddings without loading text model weights."""

    def __init__(
        self,
        visual_encoder: Any,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.visual_encoder = visual_encoder
        self.cache = TextEmbeddingCache(cache_dir)

    @staticmethod
    def _as_vector(value: Any, dimension: int) -> torch.Tensor:
        try:
            vector = torch.as_tensor(value, dtype=torch.float32).detach().cpu().reshape(-1)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError("Embedding must be a valid numeric vector.") from exc
        if vector.numel() != dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {dimension}, got {vector.numel()}."
            )
        if not torch.isfinite(vector).all():
            raise RuntimeError("Embedding contains non-finite values.")
        norm = torch.linalg.vector_norm(vector, ord=2)
        if not torch.isfinite(norm) or not torch.allclose(
            norm,
            torch.ones_like(norm),
            rtol=1e-5,
            atol=1e-6,
        ):
            raise RuntimeError("Embedding is not unit-normalized.")
        return vector

    def evaluate(
        self,
        image: Any,
        eligible_requirement_names: Iterable[str],
        target_requirement_name: str | None = None,
    ) -> dict[str, Any]:
        candidate_names = list(eligible_requirement_names)
        if any(not isinstance(name, str) or not name.strip() for name in candidate_names):
            return visual_result(
                visual_executed=False,
                visual_status="invalid_requirement_name",
                reason="The eligible visual candidate set contains an invalid requirement name.",
            )
        names = list(dict.fromkeys(candidate_names))

        if self.visual_encoder is None:
            return visual_result(
                visual_executed=False,
                visual_status="missing_vision_model",
                reason="The Stage 1 vision encoder is unavailable.",
            )
        if not names:
            return visual_result(
                visual_executed=False,
                visual_status="no_eligible_requirements",
                reason="No visual-only requirements are eligible.",
            )
        if not self.cache.cache_file.is_file():
            return visual_result(
                visual_executed=False,
                visual_status="missing_text_cache",
                visual_model_id=MODEL_ID,
                visual_model_revision=MODEL_REVISION,
                reason="The cached text embeddings are missing.",
            )

        try:
            cache_data = self.cache.load()
            entries = cache_data["entries"]
        except RuntimeError as exc:
            return visual_result(
                visual_executed=False,
                visual_status="missing_text_cache",
                reason=f"Could not read the text embedding cache: {exc}",
            )

        if not has_current_production_cache_metadata(cache_data):
            return visual_result(
                visual_executed=False,
                visual_status="stale_prompt_version",
                visual_model_id=MODEL_ID,
                visual_model_revision=MODEL_REVISION,
                reason=(
                    "The text cache metadata does not match the production prompt "
                    "version, prompt templates, tokenization, or cache format."
                ),
            )

        if target_requirement_name is not None and target_requirement_name not in names:
            return visual_result(
                visual_executed=False,
                visual_status="missing_requirement_embedding",
                visual_model_id=MODEL_ID,
                visual_model_revision=MODEL_REVISION,
                reason=(
                    f"Target requirement {target_requirement_name} is not in the "
                    "eligible visual candidate set."
                ),
            )

        text_vectors: dict[str, torch.Tensor] = {}
        for name in names:
            entry = entries.get(name)
            if not isinstance(entry, dict):
                return visual_result(
                    visual_executed=False,
                    visual_status="missing_requirement_embedding",
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=f"No cached text embedding exists for eligible requirement {name}.",
                )
            if not has_current_prompt_metadata(entry, name):
                return visual_result(
                    visual_executed=False,
                    visual_status="stale_prompt_version",
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=(
                        f"The cached text embedding for {name} does not match the "
                        "production prompt or tokenization metadata."
                    ),
                )
            if entry.get("model_id") != MODEL_ID:
                return visual_result(
                    visual_executed=False,
                    visual_status="model_metadata_mismatch",
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=f"Text cache model ID mismatch for {name}: {entry.get('model_id')}.",
                )
            if entry.get("revision") != MODEL_REVISION:
                return visual_result(
                    visual_executed=False,
                    visual_status="stale_model_revision",
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=f"Text cache revision mismatch for {name}: {entry.get('revision')}.",
                )
            if entry.get("dimension") != EMBEDDING_DIMENSION:
                return visual_result(
                    visual_executed=False,
                    visual_status="embedding_dimension_mismatch",
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=(
                        f"Text cache dimension mismatch for {name}: "
                        f"{entry.get('dimension')}."
                    ),
                )
            try:
                text_vectors[name] = self._as_vector(
                    entry.get("embedding"),
                    EMBEDDING_DIMENSION,
                )
            except RuntimeError as exc:
                error = str(exc).lower()
                status = (
                    "embedding_dimension_mismatch"
                    if "dimension mismatch" in error
                    else "non_finite_embedding"
                    if "non-finite" in error
                    else "invalid_embedding"
                )
                return visual_result(
                    visual_executed=False,
                    visual_status=status,
                    visual_model_id=MODEL_ID,
                    visual_model_revision=MODEL_REVISION,
                    reason=f"Invalid cached text embedding for {name}: {exc}",
                )

        try:
            image_result = self.visual_encoder.encode(image)
            image_embedding = image_result.embedding
            image_metadata = image_result.metadata
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            return visual_result(
                visual_executed=False,
                visual_status="invalid_image",
                reason=f"Image preprocessing or visual embedding failed: {exc}",
            )

        model_id = image_metadata.get("model_id")
        model_revision = image_metadata.get("revision")
        dimension = image_metadata.get("dimension", EMBEDDING_DIMENSION)

        if model_id != MODEL_ID:
            return visual_result(
                visual_executed=False,
                visual_status="model_metadata_mismatch",
                visual_model_id=model_id,
                visual_model_revision=model_revision,
                embedding_dimension=dimension,
                reason=f"Vision model ID mismatch: expected {MODEL_ID}, got {model_id}.",
            )
        if model_revision != MODEL_REVISION:
            return visual_result(
                visual_executed=False,
                visual_status="stale_model_revision",
                visual_model_id=model_id,
                visual_model_revision=model_revision,
                embedding_dimension=dimension,
                reason=(
                    f"Vision model revision mismatch: expected {MODEL_REVISION}, "
                    f"got {model_revision}."
                ),
            )
        if dimension != EMBEDDING_DIMENSION:
            return visual_result(
                visual_executed=False,
                visual_status="embedding_dimension_mismatch",
                visual_model_id=model_id,
                visual_model_revision=model_revision,
                embedding_dimension=dimension,
                reason=(
                    f"Embedding dimension mismatch: expected {EMBEDDING_DIMENSION}, "
                    f"got {dimension}."
                ),
            )

        try:
            image_vector = self._as_vector(image_embedding, EMBEDDING_DIMENSION)
        except RuntimeError as exc:
            status = (
                "embedding_dimension_mismatch"
                if "dimension mismatch" in str(exc).lower()
                else "non_finite_embedding"
                if "non-finite" in str(exc).lower()
                else "invalid_embedding"
            )
            return visual_result(
                visual_executed=False,
                visual_status=status,
                visual_model_id=model_id,
                visual_model_revision=model_revision,
                reason=str(exc),
            )

        matches: list[dict[str, Any]] = []
        for name in names:
            text_vector = text_vectors[name]
            similarity = torch.dot(image_vector, text_vector).item()
            if not torch.isfinite(torch.tensor(similarity)):
                return visual_result(
                    visual_executed=False,
                    visual_status="non_finite_embedding",
                    visual_model_id=model_id,
                    visual_model_revision=model_revision,
                    embedding_dimension=EMBEDDING_DIMENSION,
                    reason=f"Similarity is non-finite for {name}.",
                )
            matches.append({
                "requirement_name": name,
                "similarity": float(similarity),
            })

        matches.sort(key=lambda match: match["similarity"], reverse=True)
        if not matches:
            return visual_result(
                visual_executed=False,
                visual_status="missing_requirement_embedding",
                visual_model_id=model_id,
                visual_model_revision=model_revision,
                embedding_dimension=EMBEDDING_DIMENSION,
                reason="No valid cached text embeddings are available.",
            )

        return visual_result(
            visual_executed=True,
            visual_status="evaluated",
            visual_matches=matches,
            visual_similarity=matches[0]["similarity"],
            visual_top1_top2_margin=(
                matches[0]["similarity"] - matches[1]["similarity"]
                if len(matches) > 1
                else None
            ),
            visual_model_id=model_id,
            visual_model_revision=model_revision,
            embedding_dimension=EMBEDDING_DIMENSION,
            reason="Visual cosine ranking generated; its scores are not calibrated probabilities.",
        )
