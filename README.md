# DocVerify

DocVerify is a local-first document and image validation application. It accepts uploads through Streamlit and FastAPI, stores files and validation results in SQLite, and selects a document or visual-only pipeline from each database-backed requirement's extension allowlist. It does not use a paid API, LLM, or arbitrary-object detector.

> **Requirement schemas are illustrative drafts.** The current Resume and NOC schemas are not approved production policy. Schema results are diagnostics only and do not determine the validation decision.

## Features and architecture

- **Frontend:** Streamlit upload form, status dashboard, and persisted validation details.
- **API:** FastAPI upload endpoint, integrity/signature checks, metadata persistence, and in-process background validation.
- **Persistence:** SQLite via SQLModel. Default requirements are inserted only when missing; existing categories and allowlists are preserved.
- **Document classification:** deterministic filename aliases, semantic filename fallback, extraction/OCR, local content cues and sentence-transformer similarity, and conservative filename/content reconciliation.
- **Visual-only classification:** local SigLIP image embeddings compared with cached embeddings for dynamically configured image-only requirements; image-only uploads bypass OCR and document content classification.
- **Extraction:** PDF and DOCX text extraction; local OCR for image-based PDF pages and PNG/JPG/JPEG files.
- **Requirement diagnostics:** Pydantic schema registry and evaluator. Draft/missing/disabled schemas do not block a classification.

```text
Streamlit upload → FastAPI → private generated storage name + SQLite record
                                  ↓
                  in-process validation background task
       integrity → filename → semantic fallback → target allowlist/route
              ↙ document route            ↘ visual-only route
       extraction/OCR → content cues       SigLIP image embedding
              ↘ shared evidence reconciliation ↙
                   persistence → dashboard
```

### Project structure

| Path | Responsibility |
|---|---|
| `main.py` | FastAPI startup, upload signature checks, file persistence, and validation scheduling. |
| `frontend.py`, `frontend_visuals.py` | Streamlit upload/history UI and safe rendering of persisted visual rankings. |
| `database.py`, `models.py`, `settings.py` | SQLite configuration, SQLModel tables, default requirement seeding, and environment-backed paths. |
| `services/val_service.py` | Filename/requirement routing, document extraction or visual inference, reconciliation, and result persistence. |
| `services/requirement_routing.py` | Validates each database extension allowlist and selects document versus visual-only route. |
| `services/document_extraction.py`, `document_reader.py`, `text_extractor.py`, `ocr.py` | PDF/DOCX/image text extraction and local OCR. |
| `services/content_match.py`, `content_categories.py`, `filename_match.py`, `semantic_match.py` | Document content and filename evidence. |
| `services/visual_encoder.py`, `visual_match_service.py`, `text_embedding_service.py` | Local SigLIP image inference, checked text-cache scoring, and offline cache generation. |
| `services/evidence_reconciliation.py` | Final policy for document and visual evidence. |
| `services/requirement_registry.py`, `requirement_schema.py`, `requirement_evaluator.py` | Informational Phase 2C document requirement diagnostics. |
| `tests/` | Unit, isolated API, model-loading, routing, and regression tests. |
| `experiments/final_test/` | Supplied visual QA dataset; excluded from the Docker build context. |
| `Dockerfile`, `compose.yaml` | Container build and API/Streamlit services. |

### Validation outcomes

| Outcome | Meaning |
|---|---|
| `matched` | Document: filename and readable content agree and the target permits the extension. Visual-only: the top SigLIP category agrees with the target and clears the provisional top-two margin rule described below. |
| `needs_review` | Evidence is inconclusive, conflicts on a permitted document extension, is unavailable, or the document content is correct but its extension is disallowed. |
| `invalid` | File is empty/missing; a target-disallowed document extension is not confirmed by matching content (or content contradicts the target); or a disallowed visual extension/different clearly ranked visual category is found. |
| `processing_failed` | An unexpected processing failure occurred, or validation was interrupted by an application restart. |

### Supported formats

| Format | Implemented behavior |
|---|---|
| PDF | Extract page text first; OCR pages with insufficient text and embedded images; preserve page order and per-page diagnostics. |
| DOCX | Extract paragraphs, tables, headers, and footers. |
| PNG, JPG, JPEG | Document requirements: validate/decode with Pillow, preprocess, then OCR. Image-only requirements: route to SigLIP without OCR. |
| Legacy DOC | Not text-extracted; where allowed by a category, it receives manual review. |

Extension allowlists remain category-specific in SQLite. The global upload gate is the union of valid configured extensions intersected with the supported upload formats; final acceptance is checked against the identified target's own allowlist. A document category accepting JPG/PNG remains on the document/OCR route. An allowlist containing only supported image extensions is visual-only. Empty, malformed, or unsupported allowlists cannot produce `matched`. NOC remains an ordinary document category and currently permits PDF and DOCX, not images.

### Visual-only decision limits

The visual service compares L2-normalized SigLIP image and cached text embeddings using cosine similarity. Cosine similarity is **not calibrated confidence**. Visual-only routing requires an identified filename target, an allowed image extension, at least two eligible visual requirements, and current model/cache metadata.

The provisional target-acceptance policy requires a top cosine of at least `0.05`, plus a top-two margin of at least `0.02` for Bottle or `0.07` for other target categories. A different visual winner is treated as a contradiction only when its top cosine and top-two margin are each at least `0.05`; weaker evidence remains `needs_review`. These thresholds are dataset-informed, not calibrated. Several visible Bottle images rank Bottle first but remain under review because their score or margin misses a guard; one bottle image narrowly ranks Monitor first and also remains under review. The supplied folder contains one unrelated CCTV example and duplicated/near-duplicated positive images, so it cannot establish broad out-of-scope or category performance. A filename identifies the target only; it is not sent to the visual encoder. The guards are centralized in `services/evidence_reconciliation.py`.

## Extraction and OCR

Sparse image OCR results are retried once at native resolution with sharpening and Tesseract's single-block layout mode.

The validation service consumes one structured `ExtractionResult` shape regardless of source format. Results include format, method, status, text, page count, page-level diagnostics, OCR execution, confidence when available, warnings, and a user-safe error. PDF pages that already have meaningful text are not OCRed. Mixed PDFs retain text-extracted pages and OCR only image-based pages that need it.

OCR uses **Tesseract** through the small `pytesseract` adapter. PDF pages are rasterized locally with `pypdfium2` (no Poppler binary is needed); images are decoded/preprocessed with Pillow. Preprocessing is limited to grayscale, contrast normalization, and modest upscaling for small images.

Tesseract was selected over PaddleOCR for this application's clean printed-document use case: Tesseract is mature, CPU-capable, low-memory, easy to install on Apple Silicon and Linux, supports language packs, and does not require a deep-learning runtime or model download. PaddleOCR may perform better on difficult layouts, low-quality/rotated scans, and multilingual documents, but its model/runtime footprint and platform-specific setup are materially larger. This milestone does not include that trade-off.

The Tesseract confidence value is the arithmetic mean of non-negative word confidence values returned in its TSV output (0–100). It is an engine score, **not a calibrated probability or accuracy guarantee**. The default review threshold is 45. A missing confidence value, low score, empty OCR, timeout, or unreadable page cannot silently become `matched`; it is routed to `needs_review`. Parser bugs and unexpected exceptions are recorded as `processing_failed`. OCR output is not proof of authenticity or correctness.

Open-source components: Tesseract is Apache-2.0; `pytesseract` is a Python wrapper; Pillow is used for decoding/preprocessing; `pypdfium2` is dual Apache-2.0/BSD-3-Clause and bundles PDFium (BSD-style). See each upstream project's license and notices when redistributing.

| Dependency | Purpose and compatibility | License / footprint |
|---|---|---|
| Tesseract (system binary) | OCR engine; installed separately with Homebrew or the Linux package manager; runs on CPU and supports language packs. | Apache-2.0; comparatively small, no GPU/model framework. |
| `pytesseract` 0.3.13 | Thin Python adapter; Python ≥3.8; depends on the system executable and Pillow. | Apache-2.0; small pure-Python package. |
| Pillow 13 | Image decoding and preprocessing; Python ≥3.11; maintained wheels for macOS/Linux architectures used by the project. | MIT-CMU; moderate native image-codec dependency. |
| `pypdfium2` 5.15.2 | PDF page rasterization; Python ≥3.6; prebuilt PDFium wheels support macOS and Linux CPU architectures. | Apache-2.0/BSD-3-Clause; bundled native renderer, no Poppler install. |
| PyTorch 2.15 CPU | Tensor runtime already needed by local semantic matching; Python ≥3.11. The explicit official CPU wheel source avoids Linux CUDA/NVIDIA packages; Apple Silicon wheels require macOS 14+. | Permissive multi-license distribution; largest Python runtime dependency, especially on Linux. |

PaddleOCR was evaluated but not added: its CPU mode is available and its detection/recognition models can be more capable on difficult scans, but the Paddle runtime plus model downloads add substantial install/memory complexity across Apple Silicon and conventional Linux systems. Tesseract is the simpler and lighter fit for the current printed-document/manual-review workflow. This is a practical trade-off, not a claim that Tesseract is more accurate on every document. References: [Tesseract](https://github.com/tesseract-ocr/tesseract), [pytesseract](https://github.com/madmaze/pytesseract), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [PaddleOCR installation](https://www.paddleocr.ai/main/en/version3.x/installation.html).

## NOC document validation

NOC documents follow the same validation pipeline as every other document category. Filename matching may identify `NOC` from names such as `NOC.pdf`, but that match is only the first-stage signal. The document is still extracted (including OCR when needed), classified from its contents, reconciled with the filename result, and checked against the configured NOC file-format requirements. A filename alone never causes automatic acceptance.

## Install and run locally

Python 3.12+ and `uv` are required. The locked PyTorch CPU wheels avoid CUDA/NVIDIA runtime dependencies on Linux. On Apple Silicon, the configured official CPU wheel index provides arm64 wheels for macOS 14+; use a compatible current macOS/Python combination.

```bash
uv sync --locked --all-groups
```

The first semantic classification may download the existing `sentence-transformers/all-MiniLM-L6-v2` model from Hugging Face into its local cache. No credentials or paid service are used. Set `HF_HOME` to a persistent cache location if desired.

### macOS (including Apple Silicon)

Install the OCR engine and English language data with Homebrew, then verify both layers:

```bash
brew install tesseract
tesseract --version
tesseract --list-langs
uv sync --locked --all-groups
uv run python -c "import pypdfium2, pytesseract; print(pypdfium2.__version__); print(pytesseract.get_tesseract_version())"
```

### Linux CPU server

On Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install --yes tesseract-ocr tesseract-ocr-eng
tesseract --version
tesseract --list-langs
uv sync --locked --all-groups
```

Tesseract is a system executable; installing the Python dependencies does not install it. `pypdfium2` uses its bundled PDFium wheel. No CUDA, Poppler, or NVIDIA GPU is required.

### Start the services

Use separate terminals from the project directory:

```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000
uv run streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The API is at `http://127.0.0.1:8000`; `/health` is a minimal database readiness endpoint and `/docs` is the interactive API documentation. The frontend reads the configured SQLite database directly in read-only mode and submits uploads to the API.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DOCVERIFY_DATABASE_PATH` | `<repo>/test.db` | SQLite database path. |
| `DOCVERIFY_UPLOAD_DIR` | `<repo>/storage/uploads` | Uploaded-file storage directory. |
| `DOCVERIFY_API_URL` | `http://127.0.0.1:8000` | FastAPI URL used by Streamlit. |
| `DOCVERIFY_TESSERACT_CMD` | Search `PATH` | Override the Tesseract executable path. |
| `DOCVERIFY_OCR_TIMEOUT_SECONDS` | `60` | Per-image/page OCR timeout. Must be ≥1. |
| `DOCVERIFY_OCR_MIN_CONFIDENCE` | `45` | Conservative raw confidence threshold, 0–100. |
| `DOCVERIFY_PDF_RENDER_SCALE` | `2` | PDFium rendering scale for OCR. Must be >0. |
| `DOCVERIFY_VISUAL_MODEL_DIR` | `<repo>/experiments/siglip_vision_extraction/artifacts/vision_encoder` | Local SigLIP vision-only artifact directory. No model is downloaded at application startup. |
| `DOCVERIFY_TEXT_EMBEDDING_CACHE_DIR` | `~/.cache/docverify/models/siglip-text-embeddings` | Directory containing cached embeddings for current visual-only requirements. |
| `HF_HOME` | Hugging Face default | Cache location for the local sentence-transformer model. |

Set environment variables in the shell or process manager before starting both services. Python settings do not load `.env` files automatically; Compose uses `.env` for Compose interpolation, while container environment is explicitly set in `compose.yaml`. Do not commit credentials or local environment files. No application-level upload-size limit is imposed; deployments must manage request and resource budgets at their infrastructure boundary.

The visual model is `google/siglip2-base-patch16-224`, pinned to revision
`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` (768-dimensional embeddings). The
inference service loads only a local `SiglipVisionModel`; it does not load the
text tower or tokenizer during upload validation. Images are converted to RGB,
processed at the checkpoint's 224 × 224 input size, rescaled and normalized
with the checkpoint image processor, then L2-normalized before comparison.
The local vision artifact must include `config.json`, `model.safetensors`,
and `preprocessor_config.json`. Cached text entries record their model ID,
revision, dimension, prompt and tokenization metadata. A missing model,
stale/missing cache, or missing requirement embedding leaves visual evidence
unavailable and requires review.

The production prompt-template version is `v2`, with these prompts:

| Requirement | Prompt |
|---|---|
| Bottle | `a photograph of a bottle, a container used to hold liquids.` |
| Monitor | `a photograph of a computer monitor, an electronic display screen.` |
| Fire Extinguisher | `a photograph of a fire extinguisher, portable firefighting equipment.` |

The existing local text cache is used at runtime; do not regenerate it as
part of ordinary startup or validation. For an explicitly reviewed visual
requirement change, update its production prompt in
`services/text_embedding_service.py`, review/version the prompt metadata, and
generate/cache embeddings with the pinned checkpoint while offline where
possible:
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m services.text_embedding_service`.
Verify the cache revision, prompt metadata, dimensions and normalized vectors
before enabling the changed requirement.

For local image testing, `DOCVERIFY_VISUAL_MODEL_DIR` defaults to the extracted
artifact in this repository. Compose mounts that artifact read-only at
`/models/vision_encoder` and mounts the existing host text cache read-only at
`/models/text_embeddings`. Set `DOCVERIFY_TEXT_EMBEDDING_CACHE_HOST_DIR` to
override the host cache directory used by Compose. Do not copy model weights or
regenerate the text cache merely to make startup succeed.

## Database, storage, and recovery

Tables are `Requirements`, `UploadedFile`, and `ValResults`. `ValResults.file_id` is a foreign key to `UploadedFile.id`; SQLite foreign-key enforcement is enabled on each connection. Upload and validation timestamps use SQLite `CURRENT_TIMESTAMP` (UTC, stored without a timezone marker). Structured extraction/classification diagnostics are persisted as JSON in the result's `reasons` field.

At startup, `SQLModel.metadata.create_all()` creates missing tables; it **does not migrate existing tables**. Initialization seeds only absent default requirement names and does not overwrite existing extension allowlists. This milestone does not change the database schema, so no migration is required. Before any future schema change, stop both services, make a verified backup, and use a versioned migration (for example Alembic); never delete/reset an existing database to upgrade.

For a local backup, stop the API if a consistent file-and-database snapshot is required, then use SQLite's backup API:

```bash
sqlite3 test.db ".backup 'docverify-backup.db'"
```

Also back up `storage/uploads` (or the configured upload directory); database rows alone do not contain the documents. To restore, stop both services, restore the database and matching upload tree to their configured paths, preserve restrictive ownership/permissions, then start the API. Do not restore only one side of the pair.

On startup, records left in `uploaded` or `processing` are changed to `processing_failed` with an explanation; the files and prior checklist are not reset. Repeated initialization does not duplicate default categories. Re-running validation updates that upload's latest result rather than creating duplicate rows.

### Adding or changing requirements

The `Requirements` table is the source of requirement names and each
requirement's JSON `allowed_extensions` list. Startup inserts missing default
rows but does not overwrite existing rows. Stop both services and back up the
database before changing this checklist. Keep extensions in the supported
upload set (`.pdf`, `.docx`, `.doc`, `.jpg`, `.jpeg`, `.png`). A requirement
whose valid allowlist contains only supported image extensions is routed to
visual-only validation; an allowlist that includes a document extension uses
the document extraction/OCR path. The upload form's global extension choices
are the union of configured allowlists; final extension eligibility remains
requirement-specific.

The database controls which categories exist and which extensions are
eligible. It does not define how filenames or document contents are
recognized. Recognition aliases/descriptions remain in the applicable Python
modules. Visual candidates are derived at validation time from requirements
whose valid allowlists contain only supported image extensions; there is no
second candidate-category registry. A new visual category also needs an
explicit reviewed prompt in `services/text_embedding_service.py` and a
compatible cached text embedding before it can be evaluated.

#### Bottle example

The configured Bottle row allows JPG/JPEG. That image-only allowlist routes
eligible uploads through SigLIP. Adding another database row does not add a
Bottle prompt or create a text embedding. The current prompt/cache and
conservative guards are documented above. The supplied QA images include
plastic water, glass, branded, and reusable bottles; some clear examples remain
under review because the measured score or margin is weak. Do not treat
highest-ranked Bottle as proof of acceptance or add a brand/file-specific
rule.

#### Removing a category

Remove a custom category by editing/deleting its row in the configured SQLite
database after a backup. The application has no checklist-editing endpoint or
admin UI. `database.init_db()` re-creates the built-in default document rows
if they are deleted, but does not automatically recreate custom Bottle,
Monitor, or Fire Extinguisher rows. Removing a row does not erase uploaded
files or historical validation results. Keep the database and upload files
paired when backing up or restoring.

For a new document category, update the checklist and the applicable
filename/content classification definitions (for example
`services/content_categories.py`); add a schema in
`services/requirement_registry.py` only if schema diagnostics are needed.
Schemas currently in that registry are drafts and do not determine validation
decisions. For a new visual-only category, also add and review its production
prompt, then populate and verify its cached embedding as described above.
Do not change an existing prompt, model revision, or cache as an incidental
database edit.

## Background processing and health

Validation uses FastAPI `BackgroundTasks` in the API process. Scheduling errors and unexpected processing errors are recorded as `processing_failed`; OCR/parser reliability problems are `needs_review`. Work is **not durable**: it does not survive process termination, retries are not automatic, and multiple API workers do not share an in-memory queue. A restart marks stale work as failed rather than claiming success. Use a durable queue and operational retry design only if future workload requires it.

SQLite is appropriate for local/small single-host workloads, not high-concurrency multi-host writes. Keep the database and upload files on persistent storage, monitor disk space and logs, and test restore procedures. The API's `/health` checks basic database connectivity; it does not test OCR availability, model-cache access, or processing capacity.

## Testing

```bash
uv run pytest -q
git diff --check
```

Tests use temporary SQLite databases and temporary file storage. OCR engine behavior is mocked for deterministic unit/integration tests; a small real Tesseract smoke test runs only when `tesseract` is installed. No fixture requires personal documents, model downloads, GPU, or external OCR services.

The runtime configuration suite uses small checked-in visual fixtures. When a
local pinned SigLIP model and current text cache are installed, it also loads
the real model and sends those images through `/upload`, then checks the
persisted status and diagnostics. Model-backed checks skip when those optional
artifacts are unavailable; standard tests do not download model files.
Document/NOC upload tests use generated PDF/DOCX samples and controlled OCR or
content-classification responses where noted in the tests. 

The executed image rankings, policy outcomes, missing hard-negative categories, and limitations were evaluated using a historical manual QA matrix that depends on the excluded QA dataset and is not included in this release repository.
### Supervisor manual-test checklist

1. Confirm `Requirements` has the expected image-only allowlists for Bottle,
   Monitor, and Fire Extinguisher, and document-only/mixed allowlists for
   Resume, NOC, and the other document categories.
2. Start the API and Streamlit with the same `DOCVERIFY_DATABASE_PATH` and
   `DOCVERIFY_UPLOAD_DIR`; check `/health` and open `/docs`.
3. Upload one clear image per visual category using a category-identifying
   filename. Confirm a persisted visual result is present and extraction and
   content validation are absent for the image-only category.
4. Upload an ambiguous or unrelated image. Confirm it is `needs_review` or
   `invalid` according to the existing evidence guards; a top rank alone is
   not acceptance.
5. Upload a document-category JPG/PNG and confirm extraction/OCR runs. Upload
   `NOC.pdf` and confirm PDF extraction (and OCR when the PDF is image-only)
   and content validation run.
6. Try an unsupported extension and a supported extension with mismatched
   bytes. Confirm the request is rejected before a file/result is persisted.
7. Check the Streamlit Recent Activity/details view against `UploadedFile`
   and the latest `ValResults` row in the configured database.
8. Record unclear, blurry, rotated, dark, occluded, unfamiliar-brand, and
   out-of-scope examples as separate cases. Do not infer broad model accuracy
   from the supplied small and partially duplicated dataset.

### Troubleshooting

| Symptom | Check |
|---|---|
| Upload says unsupported format | Check the extension against the union of valid database allowlists and the supported set `.pdf`, `.docx`, `.doc`, `.jpg`, `.jpeg`, `.png`. |
| Upload is rejected for signature mismatch | Confirm the actual bytes match the filename extension; MIME headers are not trusted. |
| Frontend history is empty while API uploads succeed | Confirm API and Streamlit use the same `DOCVERIFY_DATABASE_PATH`; Streamlit opens SQLite read-only. |
| Visual result is unavailable | Check `DOCVERIFY_VISUAL_MODEL_DIR` contains the local vision artifact and `DOCVERIFY_TEXT_EMBEDDING_CACHE_DIR` contains current v2 cache metadata/entries. Startup does not download SigLIP. |
| Visual image remains `needs_review` | Inspect persisted `visual_matches`, top score, top-two margin, and reconciliation reason. Similarities are uncalibrated; do not respond by assuming the top category is correct. |
| Scanned document is not matched | Inspect extraction status, OCR usage/confidence, timeout/error, content matches, and reconciliation details. Poor or absent text is routed to review. |
| Upload reports `processing_failed` | Inspect server logs for the internal error; the stored reason is intentionally user-safe. Retry is not automatic. |
| Visual model/cache unavailable in Compose | Rerun `./scripts/prepare_models.sh`; inspect `docverify_models` and API startup logs. Existing artifacts are preserved. |

## Security and threat model

Uploaded filenames and bytes are untrusted. The API reduces names to a basename for metadata, creates random storage names exclusively with private file permissions, validates extension allowlists and PDF/DOCX/JPEG/PNG signatures, and reports user-safe diagnostics. DOCX, PDF, and image parsers remain complex native/Python attack surfaces; update dependencies and run the service as a non-root user with private persistent storage. The Docker configuration uses a non-root user, read-only application filesystem, dropped Linux capabilities, and separate persistent volumes.

Residual risks:

- `/upload` has **no authentication or authorization**. The default local bind and Compose host ports use loopback, but an exposed endpoint allows anyone reaching it to store documents and trigger CPU/memory-intensive parsing/OCR. Do not publish it directly to the internet.
- There is no arbitrary application upload-size cap, per-user quota, rate limit, or OCR concurrency limit. Large or pathological inputs can exhaust disk, memory, CPU, or worker capacity. Apply trusted reverse-proxy/request limits, process limits, monitoring, and network restrictions appropriate to the deployment.
- Signature checks detect common extension mismatches but do not prove a file is safe. ZIP bombs, malformed/encrypted PDFs, decoder vulnerabilities, embedded content, and denial-of-service inputs remain possible. OCR has a per-page timeout, but PDF parsing/rendering and the whole validation task are not sandboxed or globally timed.
- SQLite and uploads contain potentially sensitive documents. Restrict host/volume access, use encrypted storage/backups where required, define retention/deletion policy, and protect logs. Authentication does not exist in this milestone.
- Full user authentication should be added before multi-user/public deployment. Recommended future path: OIDC Authorization Code + PKCE at a trusted reverse proxy or identity-aware gateway, protecting both Streamlit and FastAPI. The proxy must strip client-supplied identity headers, the API must only accept trusted proxy traffic, and authorization/tenant checks must be implemented server-side. An app-native FastAPI session-cookie approach is possible but must also protect Streamlit and its direct database access. A self-hosted identity provider can avoid paid identity services; no provider is selected here.

## Container and deployment readiness

See the [Docker handover](#docker-handover-recommended) and [deployment guide](docs/DEPLOYMENT.md). The API is internal to Compose; only the Streamlit port binds to loopback. Database, uploads, and model artifacts persist in named volumes. Docker runtime verification status is recorded in [the release audit](docs/RELEASE_AUDIT.md).

## Known limitations and future scope

- Semantic matching depends on a local sentence-transformer model and CPU PyTorch; model scores are similarity signals, not probabilities.
- Tesseract is strongest on reasonably clean printed text; handwriting, skew, complex tables/layouts, low-quality scans, and languages without installed trained data may be unreliable and require manual review.
- DOC, office formats other than DOCX, handwriting recognition, authenticity checks, and requirement-schema production policy are out of scope.
- Authentication, authorization, quotas, document retention, a durable queue, and high-concurrency database support are deferred.
- Draft requirement schemas are illustrative only; they must not be activated as business policy without owner approval.

Potential future work includes reviewed category policies, OCR quality evaluation against approved representative fixtures, explicit retention/deletion workflows, proxy/OIDC authentication, and a durable job system if operations demand it.

## Docker handover (recommended)

Requires Docker Engine/Desktop with the Compose v2 plugin and several GB of free disk space for the image plus the pinned SigLIP checkpoint/cache. Docker may need network access on the first model preparation. Model files and runtime data are kept in named Docker volumes, outside the application image.

1. Clone this repository and enter its root directory. The API remains internal to Compose; only the Streamlit port is published on loopback.
2. Prepare the pinned model artifacts once:

   ```bash
   ./scripts/prepare_models.sh
   ```

   The script builds the runtime image, initializes SQLite, appends the sample Bottle/Monitor/Fire Extinguisher rows only when absent, then reuses matching local artifacts/cache when available or downloads/extracts the pinned model on a clean clone. Existing requirement rows are preserved. Hugging Face downloads use `google/siglip2-base-patch16-224` revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. A conflicting persistent vision artifact causes a stop; it is not overwritten.

3. Start the application with the handover command:

   ```bash
   docker compose -p docverify up --build -d
   ```

4. Open **http://127.0.0.1:8501**. If that port is occupied, set `DOCVERIFY_FRONTEND_HOST_PORT` to another loopback port, for example `DOCVERIFY_FRONTEND_HOST_PORT=8502 docker compose -p docverify up --build -d`. The API is internal to Compose at `http://api:8000` and is not published to the host. Compose health-checks both services.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for configuration, data locations, backups, and troubleshooting. See [docs/REPOSITORY_CLEANUP_AUDIT.md](docs/REPOSITORY_CLEANUP_AUDIT.md) for the read-only Git classification and release file checklist. Read [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for upload and result interpretation.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [User guide](docs/USER_GUIDE.md)
- [Deployment and backup](docs/DEPLOYMENT.md)
- [Testing](docs/TESTING.md)
- [Release audit](docs/RELEASE_AUDIT.md)
- [Repository cleanup audit](docs/REPOSITORY_CLEANUP_AUDIT.md)

## Screenshots

No screenshot is included: browser automation was unavailable. The Streamlit HTTP shell and its health endpoint returned HTTP 200, but interactive browser navigation and rendering were not visually captured.

## Known limitations

Validation is conservative: ambiguous evidence is sent to `needs_review`. Visual similarity is not a calibrated probability and only applies to configured visual-only requirements. Phase 2C schemas are draft diagnostics and do not determine final decisions. Upload processing runs in-process; a process restart marks unfinished jobs `processing_failed`, so this is intended for a simple single-host deployment rather than a durable job queue. SQLite is appropriate for this single-host handover and concurrent write throughput is limited. See the QA reports for dataset coverage and manual UI limitations.
