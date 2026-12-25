#!/usr/bin/env python3
"""Extract and validate the image-only SigLIP checkpoint components."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = EXPERIMENT_DIR / "cache" / "huggingface"
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "artifacts" / "vision_encoder"
MODEL_ID = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def fail_on_checkpoint_loading_issues(loading_info: dict[str, Any]) -> None:
    issues = {
        name: loading_info.get(name, [])
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(name)
    }
    if issues:
        raise RuntimeError(
            "The pinned full checkpoint did not load cleanly; refusing extraction:\n"
            + json.dumps(issues, indent=2, default=str)
        )


def validate_checkpoint_config(config: Any, image_processor: Any) -> dict[str, Any]:
    if config.model_type != "siglip":
        raise RuntimeError(f"Expected config model_type='siglip', got {config.model_type!r}")

    vision = config.vision_config
    expected_config = {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "image_size": 224,
        "patch_size": 16,
    }
    actual_config = {key: getattr(vision, key, None) for key in expected_config}
    if actual_config != expected_config:
        raise RuntimeError(
            "Checkpoint vision configuration differs from the inspected architecture: "
            f"expected {expected_config}, got {actual_config}"
        )

    patch_count = (vision.image_size // vision.patch_size) ** 2
    if patch_count != 196:
        raise RuntimeError(f"Expected 196 image patches, got {patch_count}")

    processor_size = image_processor.size
    actual_processor = {
        "size": {"height": processor_size.get("height"), "width": processor_size.get("width")},
        "resample": int(image_processor.resample),
        "do_resize": image_processor.do_resize,
        "do_rescale": image_processor.do_rescale,
        "rescale_factor": image_processor.rescale_factor,
        "do_normalize": image_processor.do_normalize,
        "image_mean": list(image_processor.image_mean),
        "image_std": list(image_processor.image_std),
    }
    expected_processor = {
        "size": {"height": 224, "width": 224},
        "resample": 2,
        "do_resize": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    if actual_processor != expected_processor:
        raise RuntimeError(
            "Checkpoint image processor differs from the inspected configuration: "
            f"expected {expected_processor}, got {actual_processor}"
        )
    if not math.isclose(actual_processor["rescale_factor"], 1 / 255, rel_tol=0, abs_tol=1e-15):
        raise RuntimeError("Checkpoint processor rescale factor is not 1/255")

    return {
        "model_type": config.model_type,
        "vision_config": actual_config,
        "image_patch_count": patch_count,
        "output_dimension": vision.hidden_size,
        "image_processor": actual_processor,
        "input_rgb_conversion": "Images are converted to RGB before processor invocation.",
    }


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}. "
            "Choose a new --output-dir after inspecting existing artifacts."
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModel, SiglipModel, SiglipVisionModel

    full_model, loading_info = AutoModel.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        cache_dir=str(cache_dir),
        use_safetensors=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    fail_on_checkpoint_loading_issues(loading_info)
    if not isinstance(full_model, SiglipModel):
        raise RuntimeError(
            "Pinned checkpoint did not load as SiglipModel: "
            f"received {type(full_model).__name__}"
        )
    full_model.to("cpu").eval()

    image_processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        cache_dir=str(cache_dir),
        use_fast=False,
    )
    architecture_details = validate_checkpoint_config(full_model.config, image_processor)
    if not getattr(full_model.vision_model, "use_head", False) or not hasattr(
        full_model.vision_model, "head"
    ):
        raise RuntimeError("The full checkpoint does not expose the expected vision attention-pooling head")
    architecture_details["pooling_head_module"] = type(full_model.vision_model.head).__name__

    full_state = full_model.state_dict()
    vision_state = {key: value for key, value in full_state.items() if key.startswith("vision_model.")}
    if not vision_state:
        raise RuntimeError("No vision_model.* parameters found in the full checkpoint state")

    vision_model = SiglipVisionModel(full_model.config.vision_config).to(dtype=torch.float32, device="cpu")
    expected_state = vision_model.state_dict()
    expected_keys = set(expected_state)
    supplied_keys = set(vision_state)
    missing_keys = sorted(expected_keys - supplied_keys)
    unexpected_keys = sorted(supplied_keys - expected_keys)
    mismatched_keys = sorted(
        key
        for key in expected_keys & supplied_keys
        if tuple(expected_state[key].shape) != tuple(vision_state[key].shape)
    )
    extraction_check = {
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "mismatched_keys": mismatched_keys,
        "expected_key_count": len(expected_keys),
        "supplied_key_count": len(supplied_keys),
    }
    if missing_keys or unexpected_keys or mismatched_keys:
        raise RuntimeError(
            "Vision state transfer is incomplete; refusing to save:\n"
            + json.dumps(extraction_check, indent=2)
        )

    load_result = vision_model.load_state_dict(vision_state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Strict vision state loading reported discrepancies: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )
    vision_model.eval()

    vision_model.save_pretrained(output_dir, safe_serialization=True)
    image_processor.save_pretrained(output_dir)

    reloaded_model = SiglipVisionModel.from_pretrained(
        output_dir,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
    ).to("cpu").eval()
    reloaded_state = reloaded_model.state_dict()
    if set(reloaded_state) != expected_keys:
        raise RuntimeError("Saved standalone model reloaded with a different parameter-key set")
    unequal_keys = [
        key
        for key, tensor in vision_model.state_dict().items()
        if not torch.equal(tensor, reloaded_state[key])
    ]
    if unequal_keys:
        raise RuntimeError(f"Saved artifact changed vision weights: {unequal_keys}")

    parameter_count = sum(parameter.numel() for parameter in vision_model.parameters())
    full_parameter_count = sum(parameter.numel() for parameter in full_model.parameters())
    manifest = {
        "checkpoint_model_id": MODEL_ID,
        "checkpoint_revision": REVISION,
        "checkpoint_transformers_version": full_model.config.transformers_version,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "loaded_class": type(full_model).__name__,
        "standalone_class": type(vision_model).__name__,
        "artifact_directory": str(output_dir),
        "full_model_parameter_count": full_parameter_count,
        "vision_parameter_count": parameter_count,
        "vision_state_key_count": len(expected_keys),
        "extraction_method": (
            "Loaded the pinned full SiglipModel, filtered its vision_model.* state, "
            "strictly loaded SiglipVisionModel, then saved only the standalone vision model "
            "and matching image processor."
        ),
        "excluded": ["text_model.*", "logit_scale", "logit_bias", "tokenizer assets"],
        "architecture": architecture_details,
        "state_transfer": extraction_check,
        "full_checkpoint_loading_info": loading_info,
        "saved_state_reload_exact": True,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
