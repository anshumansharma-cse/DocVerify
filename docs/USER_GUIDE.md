# DocVerify user guide

## Start DocVerify

For the Docker handover, prepare model files once with `./scripts/prepare_models.sh`, then run `docker compose -p docverify up --build -d`. Open <http://127.0.0.1:8501>. To stop services while retaining data, run `docker compose -p docverify down` (do not add `-v`). Local development commands are in the README.

## Upload files

Use the upload control to select one or more supported files, then submit. Supported inputs are PDF, DOCX, legacy DOC (limited handling), PNG, JPG, and JPEG, subject to the configured requirement extension lists. Each file is checked against its extension and signature before it is recorded. The screen reports acceptance for processing; that response alone is not the validation decision. Wait for a terminal status and refresh history if necessary. The Docker preparation command configures Bottle, Monitor, and Fire Extinguisher as image-only requirements when those rows are absent; existing database rows are preserved.

## Read statuses

- **matched** — available filename and document or visual evidence agree under the configured rules.
- **needs_review** — evidence is ambiguous, missing, conflicting, unsupported for automated confirmation, or below a decision guard. Review the details manually.
- **invalid** — the file is empty/missing, violates a configured extension rule, or strong evidence contradicts the identified target.
- **processing_failed** — processing raised an error or the API restarted while a job was active.

Cosine similarity is not a probability. A high-looking value is meaningful only with the recorded candidate ranking and reconciliation reason.

## Inspect validation details

Expand a file's detail panel to inspect its detected requirement, validation method, extraction/OCR diagnostics, visual rankings (when applicable), extension checks, and reconciliation explanation. For document categories, extracted content is part of the evidence. For visual-only categories, the image is compared with eligible cached text embeddings and document OCR is skipped. Draft Phase 2C requirement schemas are informational diagnostics and do not override the final status.

## Troubleshooting

- **Frontend will not load:** check `docker compose -p docverify ps` and `docker compose -p docverify logs frontend`.
- **API is unhealthy:** inspect `docker compose -p docverify logs api`; confirm the database volume is writable and startup completed.
- **Visual result says model/cache unavailable:** run the preparation script and check that `docverify_models` is mounted. Do not remove volumes to fix this.
- **Uploads remain processing or fail:** check API logs and free disk space. API restart marks interrupted work `processing_failed`; resubmit the file.
- **OCR is empty or weak:** check image quality and whether the PDF contains readable text. Low-confidence extraction appropriately leads to review.
- **Port 8501 is occupied:** set `DOCVERIFY_FRONTEND_HOST_PORT` in an untracked `.env` file, then recreate the frontend.
