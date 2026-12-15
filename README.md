# DocVerify

**Automated document classification and requirement validation**

DocVerify is a Python application that accepts document uploads, identifies document categories, checks permitted file formats, analyses document content, and evaluates category-specific requirements.

The application uses a Streamlit frontend, a FastAPI backend, and SQLite for persistence. Its validation pipeline combines deterministic filename rules, semantic filename matching, content-based classification, and a schema-driven requirement evaluation engine.

> **Current status:** The requirement-evaluation engine is implemented, but the schemas currently present in the registry are illustrative drafts. Draft or missing schemas are not eligible for automated requirement evaluation, so documents that otherwise pass earlier stages are routed to `needs_review`.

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
- Evaluate document fields against declarative, versioned requirement schemas.
- Support mandatory fields, optional fields, alternative groups, conditional rules, and multiple evidence types.
- Store structured validation outcomes and bounded, redacted evidence snippets.
- Run validation as a FastAPI background task.
- Display upload and validation information in the Streamlit dashboard.

## Validation pipeline

Each non-empty uploaded file follows the same validation process, including NOC documents. NOC has no special bypass or exemption.

1. **File integrity:** Check that the stored file exists and is not empty.
2. **Filename rules:** Try deterministic alias matching, including normalisation for spaces, underscores, hyphens, punctuation, and CamelCase.
3. **Semantic filename fallback:** If rule-based matching is inconclusive, compare the filename with configured category descriptions.
4. **Extension validation:** For an identified category, check the extension against that category's SQLite allowlist.
5. **Document reading:** Extract text from supported PDF and DOCX files.
6. **Content identification:** Classify the extracted text using category cues and semantic matching.
7. **Reconciliation:** Compare filename and content results. Conflicting or inconclusive signals are routed to manual review rather than forcing a category.
8. **Requirement evaluation:** If a category is established, check whether an active requirement schema exists. If eligible, evaluate its configured requirements.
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
| `matched` | The category and content have been reconciled successfully, the extension is allowed, and applicable active requirements pass. |
| `needs_review` | Classification is inconclusive or conflicting, content cannot be read, or the requirement schema is missing, draft, disabled, or does not pass evaluation. |
| `invalid` | The file is missing or empty, or its extension is not allowed for the identified category. |
| `processing_failed` | An unexpected validation error prevented normal processing. |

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
uv sync --all-groups
```

This project requires Python 3.12 or newer.

### 3. Initialise the database

Run the database initialisation script:

```bash
uv run python database.py
```

Ensure the SQLite database contains the required document categories and their allowed extensions before uploading documents.

### 4. Start the FastAPI backend

```bash
uv run uvicorn main:app --reload
```

The API runs locally at:

- API root: `http://127.0.0.1:8000/`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

### 5. Start the Streamlit frontend

In a separate terminal:

```bash
uv run streamlit run frontend.py
```

Open the local URL printed by Streamlit in your browser.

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
- Upload size limits, file-signature verification, authentication, authorization, and production resource controls should be added before public deployment.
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
