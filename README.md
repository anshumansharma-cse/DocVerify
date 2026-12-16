# DocVerify

**Automated document classification and requirement validation**

DocVerify is a Python application that accepts document uploads, identifies document categories, checks permitted file formats, analyses document content, and evaluates category-specific requirements.

The application uses a Streamlit frontend, a FastAPI backend, and SQLite for persistence. Its validation pipeline combines deterministic filename rules, semantic filename matching, content-based classification, and a schema-driven requirement evaluation engine.

> **Current status:** The requirement-evaluation engine is implemented, but the schemas currently present in the registry are illustrative drafts. Requirement evaluation and schema status are recorded as diagnostics only and do not change the final classification decision. Do not use these drafts as production policy.

---

## Features

- Upload documents through a Streamlit interface.
- Store uploaded files and metadata locally.
- Persist upload records and validation results in SQLite.
- Identify document categories using rule-based filename matching.
- Use semantic filename matching when rule-based matching is inconclusive.
- Validate file extensions against category-specific allowlists stored in SQLite.
- Extract text from supported PDF and DOCX documents.
- Classify document content using category cues and semantic similarity.
- Reconcile filename and content classifications conservatively.
- Evaluate document fields against active, declarative requirement schemas for diagnostics.
- Support mandatory fields, optional fields, alternative groups, conditional rules, and multiple evidence types.
- Store structured validation outcomes and bounded, redacted evidence snippets.
- Run validation as a FastAPI background task.
- Display upload and validation information in the Streamlit dashboard.
- Initialise and seed a fresh SQLite database automatically when the API starts.
- Check known document signatures before storing uploads.

## Validation pipeline

Each non-empty uploaded file follows the same validation process, including NOC documents. NOC has no special bypass or exemption.

1. **File integrity:** Check that the stored file exists and is not empty.
2. **Filename rules:** Try deterministic alias matching, including normalisation for spaces, underscores, hyphens, punctuation, and CamelCase.
3. **Semantic filename fallback:** If rule-based matching is inconclusive, compare the filename with configured category descriptions.
4. **Extension validation:** For an identified category, check the extension against that category's SQLite allowlist.
5. **Document reading:** Extract text from supported PDF and DOCX files.
6. **Content identification:** Classify the extracted text using category cues and semantic matching.
7. **Reconciliation:** Compare filename and content results. Conflicting or inconclusive signals are routed to manual review rather than forcing a category.
8. **Requirement diagnostics:** If a category is established, record whether an active requirement schema exists. If eligible, evaluate its configured requirements; these diagnostics do not change the classification decision.
9. **Persistence:** Save the decision, explanation, and structured validation details.

### Workflow overview

```text
Document upload
      |
      v
Streamlit frontend
      |
      v
FastAPI upload endpoint
      |
      +---- Save document to storage
      |
      +---- Save upload metadata to SQLite
      |
      v
Background validation
      |
      v
File integrity checks
      |
      v
Rule-based filename matching
      |
      +---- Inconclusive? ----> Semantic filename matching
      |                                  |
      +----------------------------------+
      |
      v
Category-specific extension check
      |
      v
Document text extraction (PDF / DOCX)
      |
      v
Content classification
      |
      v
Filename-content reconciliation
      |
      v
Requirement schema lookup
      |
      +---- Active schema? ----> Requirement evaluation
      |
      +---- Draft / missing / disabled schema
      |                         |
      +-------------------------+
      |
      v
Persist result in SQLite
      |
      v
Streamlit dashboard
```

## Validation outcomes

| Outcome | Meaning |
|---|---|
| `matched` | Filename and content identify the same category, and the extension is allowed. Requirement-schema diagnostics do not affect this outcome. |
| `needs_review` | Classification is inconclusive or conflicting, content cannot be read, or another validation rule requires manual review. |
| `invalid` | The file is missing or empty, or its extension is not allowed for the identified category. |
| `processing_failed` | An unexpected validation error or a previous-process interruption prevented normal processing. |

A semantic similarity score is a matching signal, not a calibrated probability.

## Supported document categories

The initial SQLite checklist contains these categories:

1. Resume
2. NOC (No Objection Certificate)
3. Academic Transcript
4. Marksheet
5. Degree / Provisional Certificate
6. Identity Proof
7. Experience / Internship Certificate

The permitted extensions for each category are stored in the `Requirements` table. The database checklist controls which categories and extensions are available to the validation pipeline.

### NOC follows the common pipeline

NOC is treated at par with every other category. For example, `NOC.pdf` is not automatically accepted based on its filename. It goes through filename classification, extension validation, text extraction, content classification, reconciliation, and requirement-schema evaluation like the other categories.

## Requirement schema engine

The requirement engine separates document identification from checking whether a document contains the information required for its category.

Schemas are defined and validated using Pydantic models. The schema model supports:

- Mandatory fields
- Optional fields
- Alternative requirement groups
- Conditional rules
- Regex, keyword, and section-heading evidence
- Schema versions and statuses
- Field-level evaluation results
- Redacted, bounded evidence snippets

The registry currently contains illustrative draft schemas for Resume and NOC. These are explicitly **not production policy**. The other categories do not yet have schemas in the registry.

Only schemas marked `active` are eligible for automated requirement evaluation. Do not change a draft schema to `active` until its requirements have been reviewed and approved by the relevant policy owner.

## Project structure

```text
DocVerify/
├── services/
│   ├── content_categories.py
│   ├── content_match.py
│   ├── document_reader.py
│   ├── filename_match.py
│   ├── requirement_evaluator.py
│   ├── requirement_registry.py
│   ├── requirement_schema.py
│   ├── semantic_match.py
│   ├── text_extractor.py
│   └── val_service.py
│
├── storage/
│   └── uploads/
│
├── tests/
│   ├── test_content_extraction.py
│   ├── test_content_match.py
│   ├── test_filename_match.py
│   ├── test_requirement_evaluator.py
│   ├── test_requirement_schemas.py
│   └── test_val_service_stage2.py
│
├── database.py
├── frontend.py
├── main.py
├── models.py
├── pyproject.toml
├── uv.lock
├── README.md
└── .gitignore
```

Local files such as `.venv/`, SQLite database files, uploaded documents, and caches are intentionally excluded from version control.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| ORM / models | SQLModel |
| Schema validation | Pydantic |
| Semantic matching | Sentence Transformers |
| PDF extraction | pypdf |
| DOCX extraction | python-docx |
| API communication | Requests |
| Environment and dependency management | uv |
| Testing | Pytest |

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd DocVerify
```

### 2. Install dependencies

Install the project and development dependencies with uv:

```bash
uv sync --locked --all-groups
```

This project requires Python 3.12 or newer.

### 3. Database provisioning

The first FastAPI startup creates `test.db`, creates missing SQLModel tables, and seeds any missing default document categories and extension allowlists. Existing categories and their configured allowlists are preserved. No manual database provisioning is required.

### 4. Start the FastAPI backend

From the project root, in the first terminal:

```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

The API runs locally at:

- API root: `http://127.0.0.1:8000/`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

### 5. Start the Streamlit frontend

From the project root, in a separate terminal:

```bash
uv run streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501
```

Open the local URL printed by Streamlit in your browser.

The frontend is configured to call FastAPI at `http://127.0.0.1:8000` and reads the same project-local `test.db`. Database and upload paths are rooted at the project directory. No environment-variable overrides for the database path, API URL, or upload directory are currently supported.

## Running tests

Run the complete test suite from the project root:

```bash
uv run pytest -v
```

Run an individual test module:

```bash
uv run pytest tests/test_filename_match.py -v
```

The test suite covers filename matching, content extraction and classification, requirement schemas, requirement evaluation, and integrated validation scenarios.

## Current limitations and next steps

- Requirement schemas are currently illustrative drafts and are not production policy.
- Only text-based PDF and DOCX extraction is implemented. Scanned PDFs and image files require OCR or another suitable extraction path.
- FastAPI `BackgroundTasks` is suitable for the current MVP, but a durable job queue may be needed for larger workloads.
- On backend startup, uploads left in `uploaded` or `processing` by a previous process are persisted as `processing_failed`; they are not silently shown as successful.
- Authentication, authorization, upload-size controls, and production resource controls should be reviewed before public deployment. The local upload endpoint checks signatures for the configured PDF, DOC/DOCX, JPEG, and PNG formats.
- Validation rules and requirement schemas need review against representative documents and approved business policies.
- The application currently uses local file storage and SQLite; deployment may require managed storage and a production database.

## Development notes

- Do not commit `.env` files, local databases, uploaded documents, virtual environments, or secrets.
- Keep category allowlists in the database rather than duplicating them across validation modules.
- Keep filename classification, content identification, and requirement evaluation as separate stages.
- Apply the same validation pipeline to all document categories, including NOC.
- Prefer `needs_review` over an unsupported automated decision when evidence is ambiguous or incomplete.

---

**DocVerify** — document classification and requirement validation through a conservative, multi-stage automation pipeline.
