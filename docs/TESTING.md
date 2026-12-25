# Testing

## Automated suite

Install the locked development environment and run the complete suite:

```sh
uv sync --locked --all-groups
uv run --locked pytest -q
```

The suite covers filename and content classification, extraction/OCR, visual encoder and cache contracts, routing/reconciliation, runtime configuration, and API upload integration. Tests use temporary or isolated databases and the small visual fixtures in `tests/fixtures/visual/`. Standard tests do not require Docker or download model files.

## API and manual UI checks

The API is exercised through FastAPI's test client and, for the recorded QA runs, through real HTTP `POST /upload` requests with persisted result checks. For manual checks, start the API and frontend (locally or with Compose), open the Streamlit URL, submit a supported document and a visual-only image, and inspect the final persisted status and explanation. In Docker, check API readiness with `docker compose -p docverify ps` and `docker compose -p docverify logs api`; use the frontend at <http://127.0.0.1:8501> (or the configured `DOCVERIFY_FRONTEND_HOST_PORT`).

A real visual upload requires the prepared pinned vision artifact and a current text embedding cache. Three optional runtime integration checks exercise that real model and skip when those local artifacts are unavailable. To run them, make the pinned artifacts available at the configured local paths before running pytest. Do not use synthetic classifier outcomes as proof of model behavior.

## Recorded results and limits

- Final defect-closure run: **371 passed, 0 failed, 0 skipped**; see `qa_reports/final_closure/pytest_results.txt` and `CLOSURE_REPORT.md`.
- Earlier manual QA baseline, before the D-001/D-002 closure changes: **369 passed**; see `qa_reports/manual_qa_2026-12-23/QA_REPORT.md`.
- The closure report records 29 real API uploads and confirms the database/result states. The manual QA report records dataset/API outcomes and notes that interactive browser UI behavior was not verified. Its Streamlit check was an HTTP 200 shell response only.
- Current Docker build, health, frontend HTTP, DOCX/NOC/MyBottle uploads, volume persistence, and artifact reuse passed. Interactive browser automation was unavailable; see `docs/RELEASE_AUDIT.md`.

These results describe their captured revisions. The current checkout passed the locked suite: 371 passed, 0 failed, 0 skipped with local model/cache artifacts available. A clean source checkout without those optional artifacts runs the rest of the suite and skips the three model-backed checks. The sandbox required `UV_CACHE_DIR=/tmp/docverify-uv-cache` because its default cache location is inaccessible. See the release audit for details.
