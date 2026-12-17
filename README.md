# DocVerify

DocVerify is a local-first document classification and requirement-diagnostics application. It accepts document uploads through Streamlit and FastAPI, stores files and validation results in SQLite, and uses conservative filename/content agreement to classify documents. It does not use a paid API, an LLM, or a vision-language model.

> **Requirement schemas are illustrative drafts.** The current Resume and NOC schemas are not approved production policy. Schema results are diagnostics only and do not determine the validation decision.

## Features and architecture

- **Frontend:** Streamlit upload form, status dashboard, and persisted validation details.
- **API:** FastAPI upload endpoint, integrity/signature checks, metadata persistence, and in-process background validation.
- **Persistence:** SQLite via SQLModel. Default requirements are inserted only when missing; existing categories and allowlists are preserved.
- **Classification:** deterministic filename aliases, semantic filename fallback, local content cues and sentence-transformer similarity, and conservative filename/content reconciliation.
- **Extraction:** PDF and DOCX text extraction; local OCR for image-based PDF pages and PNG/JPG/JPEG files.
- **Requirement diagnostics:** Pydantic schema registry and evaluator. Draft/missing/disabled schemas do not block a classification.

```text
Streamlit upload → FastAPI → private generated storage name + SQLite record
                                  ↓
                  in-process validation background task
       integrity → filename → semantic fallback → category extension
       → PDF/DOCX extraction or OCR → content classification
       → conservative reconciliation → requirement diagnostics
       → persisted decision and extraction details → dashboard
```

### Validation outcomes

| Outcome | Meaning |
|---|---|
| `matched` | Filename and readable content agree, and the category permits the extension. |
| `needs_review` | Signals conflict or are ambiguous, extraction is incomplete/low-confidence, or manual inspection is otherwise needed. |
| `invalid` | File is empty/missing or its extension is not permitted for the identified category. |
| `processing_failed` | An unexpected processing failure occurred, or validation was interrupted by an application restart. |

### Supported formats

| Format | Implemented behavior |
|---|---|
| PDF | Extract page text first; OCR pages with insufficient text and embedded images; preserve page order and per-page diagnostics. |
| DOCX | Extract paragraphs, tables, headers, and footers. |
| PNG, JPG, JPEG | Validate/decode with Pillow, preprocess, then OCR. |
| Legacy DOC | Not text-extracted; where allowed by a category, it receives manual review. |

Extension allowlists remain category-specific in SQLite. An image is only accepted for upload if that category permits its extension. NOC currently permits PDF and DOCX, not images.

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
| `HF_HOME` | Hugging Face default | Cache location for the local sentence-transformer model. |

Set environment variables in the shell or process manager before starting both services. Do not commit credentials or local environment files. No application-level upload-size limit is imposed; deployments must manage request and resource budgets at their infrastructure boundary.

## Database, storage, and recovery

Tables are `Requirements`, `UploadedFile`, and `ValResults`. `ValResults.file_id` is a foreign key to `UploadedFile.id`; SQLite foreign-key enforcement is enabled on each connection. Upload and validation timestamps use SQLite `CURRENT_TIMESTAMP` (UTC, stored without a timezone marker). Structured extraction/classification diagnostics are persisted as JSON in the result's `reasons` field.

At startup, `SQLModel.metadata.create_all()` creates missing tables; it **does not migrate existing tables**. Initialization seeds only absent default requirement names and does not overwrite existing extension allowlists. This milestone does not change the database schema, so no migration is required. Before any future schema change, stop both services, make a verified backup, and use a versioned migration (for example Alembic); never delete/reset an existing database to upgrade.

For a local backup, stop the API if a consistent file-and-database snapshot is required, then use SQLite's backup API:

```bash
sqlite3 test.db ".backup 'docverify-backup.db'"
```

Also back up `storage/uploads` (or the configured upload directory); database rows alone do not contain the documents. To restore, stop both services, restore the database and matching upload tree to their configured paths, preserve restrictive ownership/permissions, then start the API. Do not restore only one side of the pair.

On startup, records left in `uploaded` or `processing` are changed to `processing_failed` with an explanation; the files and prior checklist are not reset. Repeated initialization does not duplicate default categories. Re-running validation updates that upload's latest result rather than creating duplicate rows.

## Background processing and health

Validation uses FastAPI `BackgroundTasks` in the API process. Scheduling errors and unexpected processing errors are recorded as `processing_failed`; OCR/parser reliability problems are `needs_review`. Work is **not durable**: it does not survive process termination, retries are not automatic, and multiple API workers do not share an in-memory queue. A restart marks stale work as failed rather than claiming success. Use a durable queue and operational retry design only if future workload requires it.

SQLite is appropriate for local/small single-host workloads, not high-concurrency multi-host writes. Keep the database and upload files on persistent storage, monitor disk space and logs, and test restore procedures. The API's `/health` checks basic database connectivity; it does not test OCR availability, model-cache access, or processing capacity.

## Testing

```bash
uv run pytest -v
```

Tests use temporary SQLite databases and temporary file storage. OCR engine behavior is mocked for deterministic unit/integration tests; a small real Tesseract smoke test runs only when `tesseract` is installed. No fixture requires personal documents, model downloads, GPU, or external OCR services.

## Security and threat model

Uploaded filenames and bytes are untrusted. The API reduces names to a basename for metadata, creates random storage names exclusively with private file permissions, validates extension allowlists and PDF/DOCX/JPEG/PNG signatures, and reports user-safe diagnostics. DOCX, PDF, and image parsers remain complex native/Python attack surfaces; update dependencies and run the service as a non-root user with private persistent storage. The Docker configuration uses a non-root user, read-only application filesystem, dropped Linux capabilities, and separate persistent volumes.

Residual risks:

- `/upload` has **no authentication or authorization**. The default local bind and Compose host ports use loopback, but an exposed endpoint allows anyone reaching it to store documents and trigger CPU/memory-intensive parsing/OCR. Do not publish it directly to the internet.
- There is no arbitrary application upload-size cap, per-user quota, rate limit, or OCR concurrency limit. Large or pathological inputs can exhaust disk, memory, CPU, or worker capacity. Apply trusted reverse-proxy/request limits, process limits, monitoring, and network restrictions appropriate to the deployment.
- Signature checks detect common extension mismatches but do not prove a file is safe. ZIP bombs, malformed/encrypted PDFs, decoder vulnerabilities, embedded content, and denial-of-service inputs remain possible. OCR has a per-page timeout, but PDF parsing/rendering and the whole validation task are not sandboxed or globally timed.
- SQLite and uploads contain potentially sensitive documents. Restrict host/volume access, use encrypted storage/backups where required, define retention/deletion policy, and protect logs. Authentication does not exist in this milestone.
- Full user authentication should be added before multi-user/public deployment. Recommended future path: OIDC Authorization Code + PKCE at a trusted reverse proxy or identity-aware gateway, protecting both Streamlit and FastAPI. The proxy must strip client-supplied identity headers, the API must only accept trusted proxy traffic, and authorization/tenant checks must be implemented server-side. An app-native FastAPI session-cookie approach is possible but must also protect Streamlit and its direct database access. A self-hosted identity provider can avoid paid identity services; no provider is selected here.

## Container and deployment readiness

The Docker Compose setup preserves the two existing processes and shares only the SQLite volume with Streamlit; API upload/model data use separate persistent volumes. The image installs Tesseract English data and uses CPU-only PyTorch. Host ports bind to loopback by default.

Override the host-side Compose ports if 8000 or 8501 is already occupied with `DOCVERIFY_API_HOST_PORT` and `DOCVERIFY_FRONTEND_HOST_PORT`; container ports remain 8000 and 8501.

```bash
docker compose up --build
# Streamlit: http://127.0.0.1:8501
# API:       http://127.0.0.1:8000
docker compose down
```

Compose volumes persist after `down`; avoid `docker compose down --volumes` unless intentionally deleting the database, uploads, and model cache. Back up the Compose database and upload volumes together before upgrades or maintenance. The container still needs outbound access on first use to download the local sentence-transformer model unless its cache volume is pre-populated.

**Readiness assessment:** local development is supported; the container configuration is buildable and suitable for single-host evaluation; production deployment is **not yet ready** without authentication/authorization, resource/rate controls, retention policy, monitoring/alerting, tested backup/restore, and a decision about durable jobs and SQLite concurrency. Do not expose the API or Streamlit ports publicly without a trusted TLS reverse proxy, authentication, and upload/request controls. Configure proxy host/protocol headers and Streamlit WebSocket forwarding. This project does not select a cloud provider or deploy infrastructure.

## Known limitations and future scope

- Semantic matching depends on a local sentence-transformer model and CPU PyTorch; model scores are similarity signals, not probabilities.
- Tesseract is strongest on reasonably clean printed text; handwriting, skew, complex tables/layouts, low-quality scans, and languages without installed trained data may be unreliable and require manual review.
- DOC, office formats other than DOCX, handwriting recognition, authenticity checks, and requirement-schema production policy are out of scope.
- Authentication, authorization, quotas, document retention, a durable queue, and high-concurrency database support are deferred.
- Draft requirement schemas are illustrative only; they must not be activated as business policy without owner approval.

Potential future work includes reviewed category policies, OCR quality evaluation against approved representative fixtures, explicit retention/deletion workflows, proxy/OIDC authentication, and a durable job system if operations demand it.