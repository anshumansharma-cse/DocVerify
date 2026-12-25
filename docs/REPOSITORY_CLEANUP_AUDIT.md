# Repository cleanup and release classification

**Audit date:** 2026-12-25. This classification is based on imports, runtime paths, preparation scripts, test imports, documentation links, and the actual Git index. No files were staged, deleted, or moved.

## Git state

The index has **34 tracked files and no staged changes**. There are **16 modified tracked files**:

```text
.dockerignore  .gitignore  README.md  compose.yaml  frontend.py  main.py
pyproject.toml  services/content_categories.py  services/content_match.py
services/filename_match.py  services/val_service.py  settings.py
tests/test_content_match.py  tests/test_filename_match.py
tests/test_val_service_stage2.py  uv.lock
```

Essential files that are untracked are not part of the current Git index. The exact release inclusion list is in [RELEASE_AUDIT.md](RELEASE_AUDIT.md).

## Classification

### 1. Essential production source

Keep all tracked application modules plus these currently untracked modules:

```text
frontend_visuals.py
services/evidence_reconciliation.py
services/requirement_routing.py
services/text_embedding_service.py
services/visual_categories.py
services/visual_encoder.py
services/visual_match_service.py
```

The imports from `frontend.py`, `main.py`, and `services/val_service.py` require these modules at runtime. Keep `database.py`, `models.py`, `settings.py`, the document/OCR modules, and all other services as well.

### 2. Deployment and model preparation

Required: `.dockerignore`, `.gitignore`, `Dockerfile`, `compose.yaml`, `pyproject.toml`, `uv.lock`, `scripts/prepare_models.sh`, and `scripts/ensure_visual_requirements.py`.

Also include `experiments/siglip_vision_extraction/extract_vision_encoder.py`: the clean model preparation fallback calls it. Include `experiments/siglip_vision_extraction/.gitignore` to keep local weights, caches, and environments excluded. Model weights and Hugging Face/cache files are local artifacts, not release source.

The Docker context excludes tests, docs, datasets, QA reports, the duplicate README, root dataset generator, model cache/artifacts, and unrelated experiments. It retains the single extraction helper needed by model preparation.

### 3. Tests and fixtures

Keep every tracked test and the following untracked regression tests:

```text
tests/test_frontend_visuals.py
tests/test_runtime_configuration.py
tests/test_stage4_regression.py
tests/test_stage5_routing_reconciliation.py
tests/test_stage5_visual_integration.py
tests/test_text_embedding_service.py
tests/test_visual_categories.py
tests/test_visual_encoder.py
tests/test_visual_match_service.py
```

Also include the small fixtures required by the real visual-upload integration check:

```text
tests/fixtures/visual/bottle.jpg
tests/fixtures/visual/fire_extinguisher.jpg
tests/fixtures/visual/monitor.jpg
```

The supplied personal/realistic QA datasets are not needed to run tests. Three real-model checks run when the optional pinned local model and text cache are present and skip cleanly otherwise. The locked suite passes 371 tests in this checkout with local model/cache artifacts available.

### 4. Essential user and maintainer docs

Keep `README.md` as the only canonical project entry point and include:

```text
docs/ARCHITECTURE.md
docs/DEPLOYMENT.md
docs/RELEASE_AUDIT.md
docs/REPOSITORY_CLEANUP_AUDIT.md
docs/TESTING.md
docs/USER_GUIDE.md
```

README local links pass. Architecture diagrams describe the current Streamlit → FastAPI → SQLite/upload storage paths and document/visual branches.

### 5. Historical QA and development reports

These are not runtime dependencies:

- `qa_reports/final_closure/` — retain as concise closure evidence if maintainers want release history; exclude its raw evidence from default product packaging.
- `qa_reports/manual_qa_2026-12-23/` — archive selectively. Review absolute machine paths, filenames, and upload evidence before public distribution.
- `experiments/` reports — archive selectively as development history; do not place them in the application image.
- `experiments/manual_qa_matrix.md` — historical QA guide tied to `experiments/final_test/`; retain only if that private dataset is retained with it.
- `README_DocVerify.md` — retire from canonical use because it duplicates older setup and architecture text; preserve locally pending owner review.
- `stage2_3_dataset.py` — archive as historical dataset-generation tooling. Import/reference search found no production or test dependency.

No archival moves or deletions were made.

### 6. Generated and local artifacts

Exclude from Git release and Docker context:

```text
.venv/ and other virtual environments
__pycache__/ .pytest_cache/ .ruff_cache/ .DS_Store
*.db *.sqlite *.sqlite3 and database backups
storage/ uploads and runtime-generated files
experiments/siglip_vision_extraction/cache/
experiments/siglip_vision_extraction/artifacts/
.env* secrets credentials and temporary logs
```

`.gitignore` covers virtual environments, Python/Ruff caches, IDE/macOS files, environment files, SQLite databases, storage uploads, logs, build output, and Docker data/model directories. Nested model extraction `.gitignore` covers its cache and artifacts.

### 7. Datasets and large files

Keep local originals, but exclude by default:

```text
17_12_DocVerify_Realistic/
experiments/final_test/
experiments/final_test.zip
```

These contain QA source documents/images and do not participate in runtime or regression tests. Do not delete them. Decide separately whether a private QA archive is needed.

## Release hygiene result

The Docker build context omits bulky and historical material while preserving the model-preparation helper. The source tree still contains all local datasets, reports, and experiments for owner review. No Git index changes were made. Refer to [RELEASE_AUDIT.md](RELEASE_AUDIT.md) for the exact Git release checklist and final status.
