# DocVerify v1.0 release audit

**Audit date:** 2026-12-25
**Release scope:** reproducible single-host application, release hygiene, and read-only Docker recovery assessment.

## Final application status

The working tree contains the FastAPI upload API, Streamlit interface, SQLite/SQLModel persistence, document extraction and OCR, filename/content matching, visual-only SigLIP matching, shared evidence reconciliation, and runtime configuration. The essential production modules, regression tests, model preparation scripts, and handover docs are present. The complete locked test suite passes.

## Docker verification and recovery assessment

The current Compose deployment is running and healthy. No container was stopped or recreated for this audit, and no image was built, retagged, deleted, or pruned. No volume was modified.

| Check | Result |
| --- | --- |
| API | **VERIFIED** — existing `docverify-api-1` is healthy; in-container `GET /health` returned `{"status":"ok"}`. |
| Streamlit | **VERIFIED** — existing `docverify-frontend-1` is healthy; in-container `/_stcore/health` returned HTTP 200. Host mapping is `127.0.0.1:8502`. |
| Compose configuration | **VERIFIED** — `docker compose -p docverify config --quiet` passed. |
| Current document and visual uploads | **VERIFIED from current persisted state** — three upload records and three results are in SQLite; the Internship DOCX, NOC PDF, and `MyBottle.jpg` files all exist in upload storage and have `matched` status. |
| Model artifacts | **VERIFIED** — local extracted vision artifact exists (`model.safetensors`, 371,561,688 bytes); current model volume is 463.3 MB. Prior runtime report records successful local model/cache reuse and model loading. |
| Dangling/untagged images | **VERIFIED** — `docker image ls -a --filter dangling=true` returned none. Four tagged images remain: current API/frontend and two `docverify-milestone-check-*` images. |
| Stopped containers | **VERIFIED** — no stopped or created containers remain. The two current service containers are running and healthy. |
| Build cache | **VERIFIED** — 6.906 GB is reported, including 8-day-old milestone and current-build layers. Cache entries are build layers, not tagged image manifests. |
| Historical image recovery | **NOT RECOVERABLE from inspected local resources** — the previous release audit recorded the original Dec 16 API/frontend image IDs as lost when their tags were replaced. The current image listing has no dangling images, and no stopped container references those IDs. The milestone-check images are separate images, not the original IDs. Remaining build cache does not establish a restorable image manifest or recover the old IDs. |
| Historical stopped-container metadata | **NOT RECOVERABLE** — the earlier audit recorded the old Created-state API container as replaced; current `docker ps -a` has only the two running service containers. |

This historical image/container difference is documented and does not block v1.0. The existing deployment, its three named volumes, and its current verified data remain usable. The previously recorded end-to-end checks also covered document and visual uploads followed by service restart and persistence verification; the current read-only query confirms those three rows/files remain present.

## Regression and final checks

- `UV_CACHE_DIR=/tmp/docverify-uv-cache uv run --locked pytest -q` — **PASS**, 371 passed in 7.16 seconds.
- `docker compose -p docverify config --quiet` — **PASS**.
- `sh -n scripts/prepare_models.sh` — **PASS**.
- Local links in `README.md` and `docs/*.md` — **PASS**.
- `.github/workflows/ci.yml` YAML syntax — **PASS**; hosted GitHub Actions execution remains pending the workflow being committed/pushed.
- `git diff --check` — **PASS**.
- API and Streamlit — **PASS** using read-only checks inside the existing containers.
- Live persistence — **PASS**, three DB rows, three results, all three stored files exist.
- Current full clean-clone download fallback — **NOT VERIFIED** in this audit. The previously recorded Docker run reused local artifacts. The preparation script pins the model revision and documents the download path.
- Without model/cache files, the three real-model checks in `test_runtime_configuration.py` skip. Their three small image fixtures are included in the source release. The 371-pass result above used available local model/cache files.
- Interactive browser clicks — **NOT VERIFIED**; HTTP health and upload/API behavior were verified.

## Repository cleanup summary

`README.md` remains the canonical project entry point. The six requested guides exist under `docs/`. The Docker context now explicitly excludes the second README, the dataset-generation script, and handover docs, alongside QA reports, datasets, tests, caches, and local model artifacts. The preparation script's required encoder extraction source remains allowlisted in the build context.

No source, tests, local data, datasets, or historical evidence were deleted or moved. No Git files were staged. The index remains unchanged. Historical material is classified below and in [REPOSITORY_CLEANUP_AUDIT.md](REPOSITORY_CLEANUP_AUDIT.md).

## Essential release files

All tracked files listed below are already in Git. Modified tracked files must be reviewed and included in the eventual release as appropriate. All essential untracked files must be explicitly added by the owner; untracked files are not in the current index.

**Tracked, modified:** `.dockerignore`, `.gitignore`, `README.md`, `compose.yaml`, `frontend.py`, `main.py`, `pyproject.toml`, `services/content_categories.py`, `services/content_match.py`, `services/filename_match.py`, `services/val_service.py`, `settings.py`, `tests/test_content_match.py`, `tests/test_filename_match.py`, `tests/test_val_service_stage2.py`, `uv.lock`.

**Tracked, unchanged:** `Dockerfile`, `database.py`, `models.py`, `services/__init__.py`, `services/document_extraction.py`, `services/document_reader.py`, `services/extraction_types.py`, `services/ocr.py`, `services/requirement_evaluator.py`, `services/requirement_registry.py`, `services/requirement_schema.py`, `services/semantic_match.py`, `services/text_extractor.py`, `tests/test_content_extraction.py`, `tests/test_ocr_extraction.py`, `tests/test_requirement_evaluator.py`, `tests/test_requirement_schemas.py`, `tests/test_upload_integration.py`.

**Essential untracked release files:**

- Runtime: `frontend_visuals.py`, `services/evidence_reconciliation.py`, `services/requirement_routing.py`, `services/text_embedding_service.py`, `services/visual_categories.py`, `services/visual_encoder.py`, `services/visual_match_service.py`.
- Deployment/model preparation: `scripts/ensure_visual_requirements.py`, `scripts/prepare_models.sh`, `experiments/siglip_vision_extraction/extract_vision_encoder.py`, `experiments/siglip_vision_extraction/.gitignore`.
- Regression tests: `tests/test_frontend_visuals.py`, `tests/test_runtime_configuration.py`, `tests/test_stage4_regression.py`, `tests/test_stage5_routing_reconciliation.py`, `tests/test_stage5_visual_integration.py`, `tests/test_text_embedding_service.py`, `tests/test_visual_categories.py`, `tests/test_visual_encoder.py`, `tests/test_visual_match_service.py`.
- Small test fixtures: `tests/fixtures/visual/bottle.jpg`, `tests/fixtures/visual/fire_extinguisher.jpg`, `tests/fixtures/visual/monitor.jpg`.
- Documentation: `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT.md`, `docs/RELEASE_AUDIT.md`, `docs/REPOSITORY_CLEANUP_AUDIT.md`, `docs/TESTING.md`, `docs/USER_GUIDE.md`.
- CI: `.github/workflows/ci.yml`.

## Excluded artifacts and historical material

Exclude `.venv/`, Python/test caches, databases and backups, `storage/` runtime uploads, model weights/caches, `.env*` and credentials, logs, `17_12_DocVerify_Realistic/`, `experiments/final_test/`, and `experiments/final_test.zip` from the release unless a separate private QA distribution is explicitly intended. Keep local originals intact.

Recommended handling (no files moved or deleted):

- `README_DocVerify.md`: **retire from canonical use**; it duplicates older setup and architecture material. Preserve locally until owner review. Its contents should not be treated as the project entry point.
- `stage2_3_dataset.py`: **archive as historical QA tooling**; it is not imported by production code or tests and is not part of the Docker context.
- `experiments/` reports, evaluation scripts, and datasets: **archive selectively** for maintainers; exclude raw datasets, model cache, and weights from normal Git/Docker release. Keep `extract_vision_encoder.py` in the source release because clean model preparation invokes it.
- `qa_reports/`: **archive selectively**; these are historical QA evidence, not runtime dependencies. Review machine-specific absolute paths and private filenames before any public distribution.
- `experiments/manual_qa_matrix.md`: retain only with the historical dataset it references; it is not required to run the product.

## Known limitations

- Single-host SQLite and in-process background tasks; a process restart can interrupt active work, and SQLite/table creation is not a migration or multi-host coordination system.
- No production-grade multi-user authentication or authorization is claimed.
- Classification and OCR can be inconclusive. Visual cosine scores and OCR confidence are not calibrated probabilities; manual review is expected for uncertain evidence.
- Visual matching requires prepared local model and text-cache artifacts. The no-artifact download fallback was not exercised in this final check.
- Interactive browser behavior was not manually exercised.

## Exact Git release checklist

1. Review the 16 modified tracked files listed above; `git diff --check` passes. Keep the index untouched during this review.
2. Include all 34 tracked files, retaining existing tracked tests and source. No tracked file is designated for deletion by this audit.
3. Explicitly include every essential untracked path listed above, especially the 7 production modules, both scripts plus the model extraction helper, 9 added test modules, and all 6 requested docs.
4. Exclude the datasets, ZIP, runtime artifacts, and private/local material listed above. Do not add `.venv/`, DBs, uploads, model files/caches, secrets, or generated QA output.
5. Keep `README_DocVerify.md`, historical reports, and dataset-generation tooling out of the v1.0 release set unless separately reviewed for archival distribution. No archive move was performed.
6. Confirm the resulting release snapshot still passes the locked suite and includes `pyproject.toml`, `uv.lock`, `Dockerfile`, `compose.yaml`, and the model-preparation extraction helper.
7. Stage, commit, and tag only after owner review. None of those Git operations was performed here.

## Remaining blockers

No application or deployment blocker was found. The historical image IDs and old container metadata are unavailable, but this is a documented, non-blocking difference. Git release staging/commit/tag and owner approval remain deliberately outstanding.

## Final verdict

**READY WITH DOCUMENTED LIMITATIONS**
