
# DOCVERIFY 📁
### Automated Document Validation System

DOCVERIFY is a Python-based document validation system that automates document classification and file-format verification using **rule-based filename matching** and database-driven validation rules.

The application accepts document uploads through a Streamlit interface, processes them through a FastAPI backend, identifies document categories from filenames, checks permitted file formats against a predefined SQLite checklist, and generates validation results.

The current implementation uses a **two-stage filename-only classification workflow**: deterministic rule-based matching runs first, followed by semantic classification of the filename when the rules cannot identify a category. Document contents are not read or analysed in this validation stage.

---

## 🚀 Features

- **Document Upload:** Upload multiple documents through a Streamlit interface.
- **Two-Stage Filename Classification:** Runs deterministic filename rules first and semantic filename classification only when rule-based matching is inconclusive.
- **Rule-Based Matching:** Uses predefined aliases, CamelCase handling, separator normalisation, whole-phrase matching, and ambiguity handling.
- **Semantic Filename Matching:** Uses Sentence Transformers to compare the filename (without its extension) with descriptions of configured document categories.
- **Database-Driven Checklist:** Considers only categories configured in the SQLite `Requirements` table.
- **Category-Specific Extension Validation:** Checks the uploaded extension only after a category has been confirmed, using that category's allowed extensions from SQLite.
- **Validation Traceability:** Records whether classification came from `filename_rules` or `filename_semantic`, along with the matched term or semantic similarity details.
- **Background Processing:** FastAPI schedules validation after successful uploads.
- **Validation Decisions:** Classifies documents into:
  - `matched` — a category was confirmed and its file extension is allowed.
  - `needs_review` — filename classification is weak, ambiguous, or could not identify a category confidently.
  - `invalid` — file is missing, empty, or has an extension that is not allowed for its confirmed category.
  - `processing_failed` — an unexpected validation error occurred.
- **Validation Dashboard:** Displays validation statistics, recent uploads, detected or suggested categories, classification method, semantic similarity details, extension checks, and decision explanations.
- **Automated Testing:** Pytest-based tests cover filename matching, aliases, CamelCase handling, and false-positive prevention.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| ORM | SQLModel |
| Filename Classification | Rule-based matching + Sentence Transformers semantic fallback |
| API Communication | Requests |
| Environment Management | uv |
| Testing | Pytest |
| Version Control | Git & GitHub |

---

## 🏗️ Project Structure

```text
DOCVERIFY/
│
├── services/
│   ├── __init__.py
│   ├── document_reader.py
│   ├── filename_match.py
│   ├── semantic_match.py
│   ├── text_extractor.py
│   └── val_service.py
│
├── storage/
│   └── uploads/
│
├── tests/
│   ├── test_content_extraction.py
│   └── test_filename_match.py
│
├── main.py
├── frontend.py
├── database.py
├── models.py
│
├── test.db
├── test_backup.db
│
├── pyproject.toml
├── uv.lock
├── README.md
└── .gitignore
```

### Core Components

| File | Responsibility |
|---|---|
| `main.py` | FastAPI backend, document upload endpoint, file storage, and background-task scheduling |
| `frontend.py` | Streamlit dashboard and upload interface |
| `database.py` | SQLite database connection and session management |
| `models.py` | SQLModel database table definitions |
| `services/filename_match.py` | Deterministic filename normalisation and rule-based category matching |
| `services/semantic_match.py` | Filename-only semantic classification fallback; compares filename stems with configured category descriptions |
| `services/text_extractor.py` | Text extraction for text-based PDF and DOCX (paragraphs, tables, headers, footers) with typed extraction errors (Phase 1 preparation; not yet wired into validation) |
| `services/document_reader.py` | Safe document-reading wrapper returning extracted text, metadata, and structured error/empty statuses (Phase 1 preparation; not yet wired into validation) |
| `services/val_service.py` | Orchestrates both filename-classification stages, category-specific extension checks, and result persistence |
| `tests/test_filename_match.py` | Automated tests for filename matching |
| `tests/test_content_extraction.py` | Automated tests for PDF/DOCX text extraction and structured extraction error handling |
| `test.db` | Active SQLite database |
| `test_backup.db` | Database backup |

---

## ⚙️ How It Works

1. A user uploads one or more documents through the Streamlit dashboard.
2. FastAPI receives the uploaded files.
3. Uploaded files are stored locally, and their metadata is recorded in SQLite.
4. A background validation task is scheduled.
5. The validation service retrieves the uploaded-file record and configured document requirements.
6. The validation service first asks the rule-based filename matcher to identify a category using configured aliases.
7. If rule-based matching is inconclusive, the semantic matcher analyses only the filename stem (the filename without its extension) and compares it with descriptions of categories configured in the `Requirements` table.
8. If neither stage confirms a category, the result is `needs_review`; the extension is displayed but is not evaluated against a category allowlist.
9. Once a category is confirmed, the validation service looks up that category's permitted extensions in SQLite and performs the final extension pass/fail check.
10. The classification method, supporting details, extension result, and final decision are stored in SQLite.
11. The Streamlit dashboard displays the validation outcome.

### Validation Workflow

```text
User Upload
    |
    v
Streamlit Frontend
    |
    v
FastAPI Backend
    |
    v
File Storage + SQLite
    |
    v
Background Validation
    |
    v
Rule-Based Filename Matching
    |
    v
Category confirmed?
    |
    +---- Yes --------------------+
    |                             |
    No                            v
    |                    Category Allowlist Lookup
    v                             |
Semantic Filename Matching       v
    |                    Extension Pass/Fail Check
    v                             |
Category confirmed?              |
    |                             |
    +---- No: needs_review        |
    |                             |
    +---- Yes --------------------+
    |
    v
Validation Decision
    |
    v
SQLite Result Storage
    |
    v
Streamlit Dashboard
```

---

## 📋 Validation Categories

The initial checklist includes seven document categories:

1. Resume
2. NOC (No Objection Certificate)
3. Academic Transcript
4. Marksheet
5. Degree / Provisional Certificate
6. Identity Proof
7. Experience / Internship Certificate

Permitted file extensions are maintained in the SQLite `Requirements` table.

This allows checklist rules and permitted formats to be modified through the database rather than hardcoding every category-specific extension rule into the validation service.

---

## 🔎 Filename Matching

DOCVERIFY uses a two-stage filename-only classification system.

### Stage 1: Rule-Based Filename Matching

The rule-based matcher runs first. It uses configured aliases and performs:

- Case normalisation.
- CamelCase boundary detection.
- Underscore and hyphen normalisation.
- Punctuation handling.
- Whole-phrase matching.
- Longest-alias preference.
- Ambiguity handling.
- Database checklist category verification.

### Example Matches

| Uploaded Filename | Detected Category |
|---|---|
| `NOC.pdf` | NOC |
| `AnshumanNOC.pdf` | NOC |
| `Anshuman_NOC.pdf` | NOC |
| `NoObjectionCertificate.pdf` | NOC |
| `MyResume.pdf` | Resume |
| `AcademicTranscript.pdf` | Academic Transcript |
| `Semester_Marksheet.pdf` | Marksheet |
| `knockout_report.pdf` | No match |
| `random_document.pdf` | No match |

Only categories configured in the database checklist can be returned as matches.

### Stage 2: Semantic Filename Matching

If rule-based matching is inconclusive, the semantic matcher compares the filename stem (excluding `.pdf`, `.docx`, and other extensions) against descriptions of the categories configured in SQLite. It uses the `sentence-transformers/all-MiniLM-L6-v2` model. The semantic matcher does not open files or inspect their contents.

The semantic matcher uses a similarity threshold and an ambiguity margin. A weak top score or close competing scores produces `needs_review` rather than forcing a category. Similarity scores are ranking signals, not calibrated probabilities or confidence percentages.

### Example Fallback Behaviour

A filename such as `My_College_Leaving_Document.pdf` may not contain an exact configured alias. The semantic stage can suggest a category based on the filename wording. If the result is ambiguous, the file remains `needs_review` for manual review.

NOC is treated like every other configured category: it can be identified by the rule-based matcher or suggested by the semantic filename fallback. There is no NOC-specific content-reading path.

### NOC Example

For example:

```text
NOC.pdf
    |
    v
Filename identifies NOC
    |
    v
NOC exists in database checklist
    |
    v
.pdf is an allowed extension
    |
    v
Decision: matched
```

**Important:** NOC documents are not opened or read during this validation process. Semantic matching, when needed, analyses the filename only—not the document content.

---

## 🗄️ Database Design

DOCVERIFY uses SQLite with SQLModel for database interaction.

The database maintains:

- Document requirements and permitted extensions.
- Uploaded-file metadata.
- Validation results and decisions.

The `Requirements` table acts as the configurable checklist for supported document categories.

The validation service retrieves the relevant checklist entry after a category has been confirmed. It then checks the uploaded file extension against that category's allowed formats. If classification remains inconclusive, the extension check is recorded as not evaluated because there is no confirmed category against which to apply an allowlist.

---

## 📊 Validation Results

| Decision | Meaning |
|---|---|
| `matched` | A category was confirmed by filename rules or semantic filename matching, and the extension is allowed |
| `needs_review` | Filename classification is below threshold, ambiguous, or otherwise inconclusive; extension check is not evaluated |
| `invalid` | File is missing, empty, or its extension is disallowed for the confirmed category |
| `processing_failed` | Unexpected validation error |

The dashboard displays validation counts, recent activity, detected or suggested categories, the classification method, matched filename terms or semantic similarity scores, category-allowed extensions, extension-check status, and validation reasons.

Semantic similarity scores are not probabilities. They are used only to rank filename-to-category matches and determine whether a result is strong and distinct enough to confirm.

---

## 🧪 Testing

The project uses Pytest for automated testing.

Tests currently cover:

- **Filename matching (`tests/test_filename_match.py`):**
  - Exact filename matches.
  - Filename aliases.
  - CamelCase filenames.
  - Underscore and hyphen handling.
  - Resume and academic document classification.
  - False-positive prevention.
  - Unknown filenames.
  - Categories missing from the configured checklist.
- **Content extraction & error handling (`tests/test_content_extraction.py`):**
  - Text-based PDF extraction.
  - DOCX extraction across paragraphs, tables, headers, and footers.
  - Blank/scanned PDFs and empty DOCX files (`empty_or_scanned`).
  - Encrypted PDFs (`encrypted`), corrupt files (`unreadable`), unsupported formats (`unsupported_format`), and missing files (`missing`).

Run the test suite from the project root:

```bash
uv run --project . --with pytest pytest -v
```

---

## 💻 Installation & Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/anshumansharma-cse/DocVerify
cd DocVerify
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Start the FastAPI backend

```bash
uv run uvicorn main:app --reload
```

Backend:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### 4. Start the Streamlit frontend

Open another terminal in the project directory:

```bash
uv run streamlit run frontend.py
```

Dashboard:

http://localhost:8501

---

## ⚠️ Current Limitations

DocVerify is currently an MVP focused on filename-based document classification and file-format validation.

- Classification depends on filename wording; semantic matching may still leave unfamiliar or ambiguous names for manual review.
- The system does not inspect document contents in this stage.
- The system does not verify document authenticity.
- A correctly named file may contain incorrect or unrelated content and still pass filename-based validation.
- Scanned PDFs, OCR, and image-based document recognition are not implemented in the current workflow.
- Uploaded documents and SQLite databases are currently stored locally.
- The current background-task implementation is intended for a lightweight MVP, not a distributed production workload.

A `matched` result indicates that the filename classification stage confirmed a category and the file passed that category's extension check. It does not establish the authenticity or correctness of the document.

---

## 🔮 Future Scope

Potential improvements include:

- Content-based verification for document categories where it is appropriate.
- OCR integration for scanned PDFs and image documents.
- Multilingual document recognition.
- Configurable filename aliases through the database.
- More advanced validation rules.
- Detailed downloadable validation reports.
- Authentication and role-based access control.
- Cloud deployment and persistent storage.
- Improved background processing and job management.
- Automated integration and API testing.

---

## 👨‍💻 Author

**Anshuman Sharma**

B.Tech — Computer Science and Engineering

GitHub: [anshumansharma-cse](https://github.com/anshumansharma-cse)

Developed as a practical project exploring Python backend engineering, rule-based automation, database-driven validation, and document-processing workflows.

---

**DOCVERIFY — Making document validation smarter and more automated.**
```
