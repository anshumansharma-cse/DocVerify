"""Generate and cache text embeddings for visual-only SQLite requirements."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from database import engine
from models import Requirement
from sqlmodel import Session, select

from services.requirement_routing import (
    interpret_allowed_extensions,
    requirement_routing,
)

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
EMBEDDING_DIMENSION = 768
V1_PROMPT_TEMPLATE = "a photo of a {requirement_name}."
V1_PROMPT_TEMPLATE_VERSION = "v1"
PROMPT_TEMPLATES = {
    "Bottle": (
        "a photograph of a bottle for drinking, including disposable plastic water "
        "bottles and reusable plastic, glass, or metal bottles."
    ),
    "Monitor": "a photograph of a computer monitor, an electronic display screen.",
    "Fire Extinguisher": (
        "a photograph of a fire extinguisher, portable firefighting equipment."
    ),
}
PROMPT_TEMPLATE_VERSION = "v2"
TOKENIZATION_VERSION = "left-max-length-eos-v1"
TOKENIZATION_MAX_LENGTH = 64
TOKENIZATION_METADATA = {
    "version": TOKENIZATION_VERSION,
    "padding": "max_length",
    "padding_side": "left",
    "max_length": TOKENIZATION_MAX_LENGTH,
    "return_attention_mask": True,
    "pooling_position": "final_eos",
}
CACHE_FORMAT_VERSION = "2"
CACHE_FILENAME = "text_embeddings.json"


def production_cache_metadata() -> dict[str, Any]:
    return {
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "prompt_templates": dict(PROMPT_TEMPLATES),
        "tokenization": dict(TOKENIZATION_METADATA),
    }


def has_current_production_cache_metadata(cache_data: dict[str, Any]) -> bool:
    return (
        cache_data.get("cache_format_version") == CACHE_FORMAT_VERSION
        and cache_data.get("prompt_template_version") == PROMPT_TEMPLATE_VERSION
        and cache_data.get("prompt_templates") == PROMPT_TEMPLATES
        and cache_data.get("tokenization") == TOKENIZATION_METADATA
    )


def has_current_prompt_metadata(entry: dict[str, Any], requirement_name: str) -> bool:
    expected_prompt = PROMPT_TEMPLATES.get(requirement_name)
    return (
        expected_prompt is not None
        and entry.get("requirement_name") == requirement_name
        and entry.get("prompt_template") == expected_prompt
        and entry.get("prompt_template_version") == PROMPT_TEMPLATE_VERSION
        and entry.get("tokenization") == TOKENIZATION_METADATA
    )


def get_default_cache_dir() -> Path:
    return Path(
        os.getenv(
            "DOCVERIFY_TEXT_EMBEDDING_CACHE_DIR",
            str(
                Path.home()
                / ".cache"
                / "docverify"
                / "models"
                / "siglip-text-embeddings"
            ),
        )
    ).expanduser().resolve()


def parse_allowed_extensions(value: str | Iterable[str] | None) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        configuration = interpret_allowed_extensions(value)
    else:
        try:
            configuration = interpret_allowed_extensions(json.dumps(list(value)))
        except (TypeError, ValueError):
            return set()
    return set(configuration.extensions) if configuration.valid else set()


def is_visual_only_requirement(requirement: Requirement) -> bool:
    """Use the shared validated routing contract for visual-only requirements."""
    return requirement_routing(requirement).route == "visual_only"


def get_visual_only_requirements(session: Session | None = None) -> list[str]:
    """Read visual-only requirement names dynamically from SQLite."""
    owns_session = session is None
    if session is None:
        session = Session(engine)
    try:
        requirements = session.exec(select(Requirement)).all()
    finally:
        if owns_session:
            session.close()
    return [
        requirement.name
        for requirement in requirements
        if requirement.name and is_visual_only_requirement(requirement)
    ]


def validate_embedding(
    embedding: torch.Tensor | Any,
    dimension: int = EMBEDDING_DIMENSION,
) -> torch.Tensor:
    if hasattr(embedding, "detach"):
        embedding = embedding.detach()
    if hasattr(embedding, "cpu"):
        embedding = embedding.cpu()
    if hasattr(embedding, "to_dtype"):
        pass
    if hasattr(embedding, "numpy"):
        try:
            embedding = embedding.numpy()
        except (RuntimeError, TypeError):
            pass

    if isinstance(embedding, (list, tuple)):
        embedding = torch.tensor(embedding, dtype=torch.float32)
    elif not isinstance(embedding, torch.Tensor):
        try:
            embedding = torch.as_tensor(embedding, dtype=torch.float32)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError("Text encoder returned an invalid embedding.") from exc

    embedding = embedding.detach().to(dtype=torch.float32).reshape(-1)
    if embedding.numel() != dimension:
        raise RuntimeError(
            f"Expected a {dimension}-dimensional text embedding, "
            f"got shape {tuple(embedding.shape)}."
        )
    if not torch.isfinite(embedding).all():
        raise RuntimeError("Text encoder produced a non-finite embedding.")

    embedding = F.normalize(embedding, p=2, dim=-1)
    norm = torch.linalg.vector_norm(embedding, ord=2)
    if not torch.isfinite(norm) or not torch.allclose(
        norm, torch.ones_like(norm), rtol=1e-5, atol=1e-6
    ):
        raise RuntimeError("Text encoder failed to produce a unit-normalized embedding.")
    return embedding


class TextEmbeddingCache:
    def __init__(self, cache_dir: str | os.PathLike[str] | None = None) -> None:
        self.cache_dir = (
            get_default_cache_dir()
            if cache_dir is None
            else Path(cache_dir).expanduser().resolve()
        )
        self.cache_file = self.cache_dir / CACHE_FILENAME

    def load(self) -> dict[str, Any]:
        if not self.cache_file.exists():
            return {"entries": {}}
        try:
            with self.cache_file.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict) or not isinstance(data.get("entries", {}), dict):
                raise ValueError("cache JSON does not contain an entries object")
            return data
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not read the existing text embedding cache: {exc}"
            ) from exc

    def save(
        self,
        entries: dict[str, dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        data = {
            "entries": entries,
            "cache_format_version": CACHE_FORMAT_VERSION,
            **(production_cache_metadata() if metadata is None else metadata),
        }
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{CACHE_FILENAME}.",
            suffix=".tmp",
            dir=self.cache_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.cache_file)
            os.chmod(self.cache_file, 0o600)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise


class TextTowerProtocol(Protocol):
    def get_text_features(self, **kwargs: Any) -> Any:
        ...


class TextEmbeddingService:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        revision: str = MODEL_REVISION,
        cache_dir: str | os.PathLike[str] | None = None,
        prompt_template: str | None = None,
        prompt_template_version: str = PROMPT_TEMPLATE_VERSION,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.cache = TextEmbeddingCache(cache_dir)
        self.prompt_template = prompt_template
        self.prompt_template_version = prompt_template_version
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer: Any = None
        self.model: TextTowerProtocol | None = None
        self.max_sequence_length: int | None = None

    def load_model(self) -> None:
        from transformers import AutoTokenizer, SiglipModel

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
        )
        self.model = SiglipModel.from_pretrained(
            self.model_id,
            revision=self.revision,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()
        self.tokenizer.padding_side = "left"

        text_hidden_size = getattr(self.model.config.text_config, "hidden_size", None)
        self.max_sequence_length = getattr(
            self.model.config.text_config,
            "max_position_embeddings",
            None,
        )
        vision_hidden_size = getattr(self.model.config.vision_config, "hidden_size", None)
        if text_hidden_size != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected a {EMBEDDING_DIMENSION}-dimensional text tower, "
                f"got {text_hidden_size}."
            )
        if vision_hidden_size != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Text tower is incompatible with the {EMBEDDING_DIMENSION}-dimensional "
                f"Stage 1 vision tower: vision hidden size is {vision_hidden_size}."
            )
        if (
            not isinstance(self.max_sequence_length, int)
            or self.max_sequence_length != TOKENIZATION_MAX_LENGTH
        ):
            raise RuntimeError(
                f"Expected a {TOKENIZATION_MAX_LENGTH}-token SigLIP text sequence, "
                f"got {self.max_sequence_length}."
            )
        if self.tokenizer.eos_token_id is None:
            raise RuntimeError("The checkpoint tokenizer has no EOS token ID.")

    def _tokenization_metadata(self) -> dict[str, Any]:
        if self.max_sequence_length is None:
            raise RuntimeError("The text model must be loaded before tokenization.")
        return dict(TOKENIZATION_METADATA)

    def _prompt_for(self, requirement_name: str) -> str:
        if self.prompt_template is None:
            try:
                return PROMPT_TEMPLATES[requirement_name]
            except KeyError as exc:
                raise RuntimeError(
                    f"No reviewed production prompt is configured for "
                    f"{requirement_name!r}."
                ) from exc
        return self.prompt_template.format(requirement_name=requirement_name)

    def _entry_is_current(
        self,
        entry: dict[str, Any],
        requirement_name: str,
    ) -> bool:
        if not isinstance(entry, dict):
            return False
        embedding = entry.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != EMBEDDING_DIMENSION:
            return False
        try:
            validate_embedding(embedding)
        except RuntimeError:
            return False
        return (
            entry.get("requirement_name") == requirement_name
            and entry.get("model_id") == self.model_id
            and entry.get("revision") == self.revision
            and entry.get("dimension") == EMBEDDING_DIMENSION
            and entry.get("prompt_template") == self._prompt_for(requirement_name)
            and entry.get("prompt_template_version") == self.prompt_template_version
            and entry.get("tokenization") == self._tokenization_metadata()
        )

    def generate(self, requirement_names: Iterable[str]) -> dict[str, dict[str, Any]]:
        names = list(dict.fromkeys(name for name in requirement_names if name))
        if not names:
            return {}
        if names and (self.tokenizer is None or self.model is None):
            self.load_model()
        prompts = [self._prompt_for(name) for name in names]
        inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.max_sequence_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        if "attention_mask" not in inputs:
            raise RuntimeError("Tokenizer did not return the required attention mask.")
        eos_token_id = self.tokenizer.eos_token_id
        if not torch.all(inputs["input_ids"][:, -1] == eos_token_id):
            raise RuntimeError(
                "Tokenizer did not place EOS at the final pooled sequence position."
            )
        if not torch.all(inputs["attention_mask"][:, -1] == 1):
            raise RuntimeError(
                "The final pooled EOS position is masked by the tokenizer."
            )
        inputs = {
            key: value.to(device=self.device)
            if hasattr(value, "to")
            else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            features = self.model.get_text_features(**inputs)

        if isinstance(features, torch.Tensor):
            feature_tensor = features
        elif hasattr(features, "pooler_output") and features.pooler_output is not None:
            feature_tensor = features.pooler_output
        else:
            raise RuntimeError("The text tower returned no text features.")

        if feature_tensor.shape[0] != len(names):
            raise RuntimeError(
                f"Expected {len(names)} text embeddings, "
                f"got shape {tuple(feature_tensor.shape)}."
            )

        entries: dict[str, dict[str, Any]] = {}
        timestamp = datetime.now(timezone.utc).isoformat()
        for name, feature in zip(names, feature_tensor):
            embedding = validate_embedding(feature)
            entries[name] = {
                "requirement_name": name,
                "embedding": embedding.tolist(),
                "model_id": self.model_id,
                "revision": self.revision,
                "dimension": EMBEDDING_DIMENSION,
                "prompt_template": self._prompt_for(name),
                "prompt_template_version": self.prompt_template_version,
                "tokenization": self._tokenization_metadata(),
                "generated_at": timestamp,
            }
        return entries

    def update_cache(self, requirement_names: Iterable[str]) -> dict[str, dict[str, Any]]:
        names = list(dict.fromkeys(name for name in requirement_names if name))
        if names and (self.tokenizer is None or self.model is None):
            self.load_model()
        existing = self.cache.load()
        existing_entries = existing["entries"]
        reused: dict[str, dict[str, Any]] = {}
        to_generate: list[str] = []

        for name in names:
            entry = existing_entries.get(name)
            if self._entry_is_current(entry, name):
                reused[name] = entry
            else:
                to_generate.append(name)

        generated = self.generate(to_generate) if to_generate else {}
        final_entries = dict(reused)
        final_entries.update(generated)
        metadata = production_cache_metadata()
        if self.prompt_template is not None:
            metadata = {
                "prompt_template_version": self.prompt_template_version,
                "prompt_templates": {
                    name: self._prompt_for(name) for name in names
                },
                "tokenization": dict(TOKENIZATION_METADATA),
            }
        self.cache.save(final_entries, metadata)
        return final_entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate cached SigLIP text embeddings for visual-only requirements."
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument(
        "--prompt-template",
        default=None,
        help="Optional prompt template override containing {requirement_name}.",
    )
    parser.add_argument(
        "--prompt-template-version",
        default=PROMPT_TEMPLATE_VERSION,
    )
    parser.add_argument("--device", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.prompt_template is not None
        and "{requirement_name}" not in args.prompt_template
    ):
        raise SystemExit("Prompt template must contain {requirement_name}.")

    names = get_visual_only_requirements()
    service = TextEmbeddingService(
        model_id=args.model_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        prompt_template=args.prompt_template,
        prompt_template_version=args.prompt_template_version,
        device=args.device,
    )
    entries = service.update_cache(names)
    print(
        json.dumps(
            {
                "cache_file": str(service.cache.cache_file),
                "requirement_count": len(entries),
                "requirements": list(entries),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
