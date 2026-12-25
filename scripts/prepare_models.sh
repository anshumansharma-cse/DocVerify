#!/usr/bin/env sh
set -eu

# Reuse the existing Compose project and persist artifacts in its existing
# named volume. Local artifacts are optional; clean clones fall back to the
# pinned download/extraction path.
PROJECT_NAME="docverify"
VISION_SOURCE="${DOCVERIFY_VISUAL_MODEL_SOURCE:-$PWD/experiments/siglip_vision_extraction/artifacts/vision_encoder}"
TEXT_CACHE_SOURCE="${DOCVERIFY_TEXT_EMBEDDING_CACHE_HOST_DIR:-${HOME}/.cache/docverify/models/siglip-text-embeddings}"

# Build the runtime image and initialize missing tables/default requirements.
docker compose -p "$PROJECT_NAME" build api frontend
docker compose -p "$PROJECT_NAME" run --rm --no-deps api python -c 'from database import init_db; init_db()'
docker compose -p "$PROJECT_NAME" run --rm --no-deps api python scripts/ensure_visual_requirements.py

if [ -f "$VISION_SOURCE/model.safetensors" ]; then
    docker compose -p "$PROJECT_NAME" run --rm --no-deps \
        -v "$VISION_SOURCE:/reuse/vision:ro" api python -c '
import json, shutil
from pathlib import Path
source = Path("/reuse/vision")
manifest = json.loads((source / "extraction_manifest.json").read_text())
expected = ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")
if (manifest.get("checkpoint_model_id"), manifest.get("checkpoint_revision")) != expected:
    raise SystemExit("Local vision artifact is not the pinned SigLIP2 revision.")
if not all((source / name).is_file() for name in ("config.json", "model.safetensors", "preprocessor_config.json")):
    raise SystemExit("Local vision artifact is incomplete.")
destination = Path("/models/vision_encoder")
if destination.exists():
    current = json.loads((destination / "extraction_manifest.json").read_text())
    if (current.get("checkpoint_model_id"), current.get("checkpoint_revision")) != expected:
        raise SystemExit("Persistent vision artifact exists with a different revision; preserve it and investigate before replacement.")
    print("Reusing pinned vision artifact in persistent model volume.")
else:
    shutil.copytree(source, destination)
    print("Copied pinned local vision artifact into persistent model volume.")
'
else
    docker compose -p "$PROJECT_NAME" run --rm --no-deps api \
        python experiments/siglip_vision_extraction/extract_vision_encoder.py \
        --cache-dir /models/huggingface --output-dir /models/vision_encoder
fi

if [ -f "$TEXT_CACHE_SOURCE/text_embeddings.json" ]; then
    docker compose -p "$PROJECT_NAME" run --rm --no-deps \
        -v "$TEXT_CACHE_SOURCE:/reuse/text-cache:ro" api python -c '
import shutil
from pathlib import Path
source = Path("/reuse/text-cache/text_embeddings.json")
destination = Path("/models/text_embeddings/text_embeddings.json")
if not destination.exists():
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print("Copied local text embedding cache into persistent model volume.")
else:
    print("Persistent text embedding cache already exists; retaining it for validation.")
'
fi

if docker compose -p "$PROJECT_NAME" run --rm --no-deps api python -c '
from database import Session, engine
from services.text_embedding_service import (
    MODEL_ID, MODEL_REVISION, TextEmbeddingCache, get_visual_only_requirements,
    has_current_prompt_metadata, has_current_production_cache_metadata,
    validate_embedding,
)
try:
    data = TextEmbeddingCache("/models/text_embeddings").load()
    entries = data["entries"]
    names = get_visual_only_requirements()
    valid = has_current_production_cache_metadata(data)
    for name in names:
        entry = entries.get(name)
        valid = valid and isinstance(entry, dict)
        if not valid:
            break
        valid = (
            has_current_prompt_metadata(entry, name)
            and entry.get("model_id") == MODEL_ID
            and entry.get("revision") == MODEL_REVISION
        )
        if valid:
            validate_embedding(entry.get("embedding"))
    if valid:
        print(f"Reusing current text cache for {len(names)} visual requirements.")
        raise SystemExit(0)
except (OSError, RuntimeError, ValueError, KeyError, TypeError):
    pass
raise SystemExit(1)
'; then
    :
else
    docker compose -p "$PROJECT_NAME" run --rm --no-deps api \
        python -m services.text_embedding_service --cache-dir /models/text_embeddings
fi
