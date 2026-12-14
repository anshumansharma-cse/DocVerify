
# DOCVERIFY 📁
### Automated Document Validation System

DOCVERIFY is a Python-based document validation system that automates document classification and file-format verification using **rule-based filename matching** and database-driven validation rules.

The application accepts document uploads through a Streamlit interface, processes them through a FastAPI backend, identifies document categories from filenames, checks permitted file formats against a predefined SQLite checklist, and generates validation results.

The current implementation prioritises deterministic filename-based validation. It does not extract document text or use semantic similarity for classification.

---

## 🚀 Features

- **Document Upload:** Upload multiple documents through a Streamlit interface.
- **Filename-Based Classification:** Identifies document categories using predefined filename aliases and matching rules.
- **CamelCase Support:** Recognises filenames such as `AnshumanNOC.pdf`, `MyResume.pdf`, and `NoObjectionCertificate.pdf`.
- **Separator Normalisation:** Handles spaces, underscores, hyphens, and punctuation in filenames.
- **Whole-Word Matching:** Prevents accidental matches such as classifying `knockout_report.pdf` as an NOC.
- **Database-Driven Checklist:** Retrieves document categories and permitted file extensions from SQLite.
- **Extension Validation:** Checks uploaded file extensions against the permitted formats for the detected category.
- **Background Processing:** FastAPI schedules validation after successful uploads.
- **Validation Decisions:** Classifies documents into:
  - `matched` — filename category and file format accepted.
  - `needs_review` — filename does not match a configured category.
  - `invalid` — file is missing, empty, or uses an unsupported format for its category.
  - `processing_failed` — an unexpected validation error occurred.
- **Validation Dashboard:** Displays validation statistics, recent uploads, detected categories, matched filename terms, and decision explanations.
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
| Filename Classification | Custom Python rule-based matching |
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
│   ├── filename_match.py
│   └── val_service.py
│
├── storage/
│   └── uploads/
│
├── tests/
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
| `services/filename_match.py` | Filename normalisation and document-category matching |
| `services/val_service.py` | Validation logic, extension checks, and result persistence |
| `tests/test_filename_match.py` | Automated tests for filename matching |
| `test.db` | Active SQLite database |
| `test_backup.db` | Database backup |

---

## ⚙️ How It Works

1. A user uploads one or more documents through the Streamlit dashboard.
2. FastAPI receives the uploaded files.
3. Uploaded files are stored locally, and their metadata is recorded in SQLite.
4. A background validation task is scheduled.
5. The validation service retrieves the uploaded-file record and configured document requirements.
6. The filename matching service normalises the filename and searches for configured category aliases.
7. The detected category is matched against the corresponding database checklist entry.
8. The uploaded file extension is checked against the permitted formats.
9. The final validation decision and supporting details are stored in SQLite.
10. The Streamlit dashboard displays the validation outcome.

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
Filename Normalisation
    |
    v
Filename-Based Category Matching
    |
    v
Database Checklist Lookup
    |
    v
Extension Validation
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

DOCVERIFY uses a custom rule-based matching system.

The filename matching service performs:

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

Only categories configured in the database checklist can be returned as valid matches.

### NOC-Specific Behaviour

NOC validation currently follows the filename-only workflow.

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

**Important:** NOC documents are not opened or read during this validation process. No PDF text extraction, semantic matching, or content review is performed.

---

## 🗄️ Database Design

DOCVERIFY uses SQLite with SQLModel for database interaction.

The database maintains:

- Document requirements and permitted extensions.
- Uploaded-file metadata.
- Validation results and decisions.

The `Requirements` table acts as the configurable checklist for supported document categories.

The validation service retrieves the relevant checklist entry and checks the uploaded file extension against its allowed formats.

---

## 📊 Validation Results

| Decision | Meaning |
|---|---|
| `matched` | Filename category identified and extension accepted |
| `needs_review` | No configured category matched the filename |
| `invalid` | File is missing, empty, or uses a disallowed extension |
| `processing_failed` | Unexpected validation error |

The dashboard displays validation counts, recent activity, detected categories, matched filename terms, and validation reasons.

Confidence scores are not used because the current classification system is deterministic and rule-based.

---

## 🧪 Testing

The project uses Pytest for automated testing.

Tests cover:

- Exact filename matches.
- Filename aliases.
- CamelCase filenames.
- Underscore and hyphen handling.
- Resume and academic document classification.
- False-positive prevention.
- Unknown filenames.
- Categories missing from the configured checklist.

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

- Classification depends on filenames matching predefined aliases.
- Unknown or ambiguous filenames are not automatically classified.
- The system does not inspect document contents.
- The system does not verify document authenticity.
- A correctly named file may contain incorrect or unrelated content and still pass filename-based validation.
- Scanned PDFs, OCR, and image-based document recognition are not implemented in the current workflow.
- Uploaded documents and SQLite databases are currently stored locally.
- The current background-task implementation is intended for a lightweight MVP, not a distributed production workload.

A `matched` result indicates that the file passed the implemented filename and extension checks. It does not establish the authenticity or correctness of the document.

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
