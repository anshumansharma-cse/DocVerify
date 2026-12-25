# Deployment guide

## Requirements and configuration

Install Docker Engine or Docker Desktop and the Docker Compose v2 plugin. The deployment is a single-host Compose stack. First image build and pinned model preparation need internet access to download Python dependencies and Hugging Face artifacts. Budget several GB of disk space for the runtime image, full checkpoint download cache, extracted vision weights, and runtime caches. The application image does not contain model weights or datasets.

Optional Compose interpolation variables can be set in an untracked `.env` file:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOCVERIFY_FRONTEND_HOST_PORT` | `8501` | Host loopback port for Streamlit. |
| `DOCVERIFY_VISUAL_MODEL_SOURCE` | `experiments/siglip_vision_extraction/artifacts/vision_encoder` | Optional local extracted pinned artifact reused by preparation. |
| `DOCVERIFY_TEXT_EMBEDDING_CACHE_HOST_DIR` | `~/.cache/docverify/models/siglip-text-embeddings` | Optional local text cache reused by preparation. |

The API has no published host port. The frontend uses `http://api:8000` over the Compose network. Runtime paths are `/data/db/docverify.db`, `/data/uploads`, `/models/vision_encoder`, `/models/text_embeddings`, and `/models/huggingface`.

## Prepare model artifacts

From the repository root, run:

```sh
./scripts/prepare_models.sh
```

This builds the API and frontend images under Compose project `docverify`, initializes the persisted SQLite database, and appends the sample Bottle, Monitor, and Fire Extinguisher rows only when absent. It preserves existing rows and allowlists. If a local extracted vision artifact or matching text cache exists, it copies those into the persistent models volume without downloading them; otherwise it extracts/generates the artifacts from the pinned checkpoint. The model is `google/siglip2-base-patch16-224` at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. Both code paths pin that revision. A clean clone without local artifacts needs internet access for the pinned model and text cache download. Subsequent runs reuse the named volume. Vision extraction stops if its output already exists; a conflicting pinned revision also stops preparation. The script does not overwrite an existing model or requirement row.

The model and cache are host-persistent Docker named-volume data, not image layers. On the inspected machine, preparation reused the local extracted vision artifact and local text cache; it did not download SigLIP weights or regenerate embeddings. The API loads the local vision tower during startup and keeps it in memory for that process. A container restart reloads it from `/models/vision_encoder`; it does not download the vision tower again. The pinned full checkpoint stays under `/models/huggingface`, and generated text embeddings stay under `/models/text_embeddings`. The unrelated sentence-transformer model used for filename/content similarity may be downloaded into `HF_HOME` on first use and is retained in the same models volume.

## Start and stop

After preparation, the normal startup command is:

```sh
docker compose -p docverify up --build -d
```

Open <http://127.0.0.1:8501>. If that port is occupied, run `DOCVERIFY_FRONTEND_HOST_PORT=8502 docker compose -p docverify up --build -d`. Check both service health states with `docker compose -p docverify ps`; inspect output with `docker compose -p docverify logs -f api frontend`. Stop while preserving data using `docker compose -p docverify down`. `docker compose -p docverify down -v` deletes the persistent database, uploads, and model artifacts.

## Persistent volumes

| Volume | Contents | Used by |
| --- | --- | --- |
| `docverify_database` | SQLite DB and validation records | API read/write; frontend read-only |
| `docverify_uploads` | Uploaded file bytes | API |
| `docverify_models` | SigLIP artifacts, text embeddings, Hugging Face downloads | API and preparation command |

Docker owns the on-host volume paths. The image runs as UID 10001; Docker initializes fresh named volumes using the image's `/data` and `/models` directory ownership. Avoid manually changing ownership or mounting host directories over these paths without matching permissions.

## Backup and restoration

Back up all three volumes together. Stop the stack first so the database and upload tree represent one point in time. Create a local backup directory, then use a temporary Alpine container to archive each volume. The model/database/upload volume names use the stable `docverify` project prefix:

```sh
mkdir -p backups
docker compose -p docverify down
docker run --rm -v docverify_docverify_database:/source:ro -v "$PWD/backups:/backup" alpine:3.20 tar -czf /backup/database.tar.gz -C /source .
docker run --rm -v docverify_docverify_uploads:/source:ro -v "$PWD/backups:/backup" alpine:3.20 tar -czf /backup/uploads.tar.gz -C /source .
docker run --rm -v docverify_docverify_models:/source:ro -v "$PWD/backups:/backup" alpine:3.20 tar -czf /backup/models.tar.gz -C /source .
```

To restore, stop the stack, identify the matching volume names, and extract each archive into its corresponding volume using a temporary container with that volume mounted at `/target`. Restore the database, uploads, and model set from the same backup set, then run `docker compose -p docverify up -d`. Do not restore only the SQLite database: stored rows refer to uploaded bytes. Do not use `docker compose -p docverify down -v` during backup or restoration.

## Update and rebuild

After reviewing repository changes, rebuild and restart with:

```sh
docker compose -p docverify up --build -d
```

Named volumes survive image rebuilds. The SQLite initializer creates missing tables and seeds missing default requirements; it does not migrate existing table schemas or overwrite configured requirements. Back up before an update. Re-run `./scripts/prepare_models.sh` when model artifacts are missing or a reviewed requirement/cache change needs preparation. It reuses valid existing artifacts and refuses to replace a conflicting vision revision.

## Troubleshooting

- If Compose cannot connect to Docker, start Docker Desktop/Engine and check socket permissions.
- If `api` reports unhealthy, inspect its logs and confirm the database volume is writable.
- If visual inference is unavailable, check preparation output, model volume contents, and the API startup log. Missing artifacts do not prevent document workflows from starting.
- If the frontend is unhealthy or cannot reach the API, confirm both services are in the same Compose project and inspect frontend logs; use the internal URL `http://api:8000`, not `localhost`.
- If model downloads fail, confirm internet/proxy access and available disk space, then rerun the preparation script. Existing downloaded checkpoint files are retained in the model volume.
- API and frontend logs use Docker's `json-file` driver with 10 MB maximum files and three rotated files per service.
