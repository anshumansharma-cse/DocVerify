# DOCVERIFY 📁
### Automated Document Validation System

DOCVERIFY is a Python-based document validation system that automates document classification and file-format verification using semantic similarity and database-driven validation rules.

The system accepts document uploads through a web interface, identifies the likely document category using NLP embeddings, checks the uploaded file against predefined requirements, and generates a validation result.

---

## 🚀 Features

- **Document Upload:** Upload multiple documents through a Streamlit interface.
- **Semantic Classification:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to identify document categories from filenames.
- **Database-Driven Checklist:** Retrieves document requirements and permitted file extensions from SQLite.
- **Automated Validation:** Checks whether the detected document category and file extension satisfy the configured requirements.
- **Validation Decisions:** Classifies documents into:
  - `matched` — document category and extension accepted.
  - `needs_review` — classification requires manual review.
  - `invalid` — document fails the validation rules.
- **Background Processing:** FastAPI handles uploads and triggers validation in the background.
- **Dashboard:** Displays validation statistics, recent uploads, similarity scores, and decision explanations.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| ORM | SQLModel |
| NLP / Semantic Matching | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| API Communication | Requests |
| Environment Management | uv |

## 🏗️ Project Structure

```text
DOCVERIFY/
│
├── main.py
├── frontend.py
├── database.py
├── models.py
├── pyproject.toml
├── uv.lock
│
├── services/
│   ├── __init__.py
│   ├── val_service.py
│   └── semantic_match.py
│
└── storage/
    └── uploads/
```

## ⚙️ How It Works

1. A user uploads one or more documents through the Streamlit dashboard.
2. FastAPI receives the uploaded files and stores them locally.
3. File metadata is recorded in the SQLite database.
4. A background validation task is triggered.
5. The semantic matching service compares the filename against document categories stored in the database.
6. The validation service retrieves the corresponding checklist requirements.
7. The uploaded file extension is checked against the permitted formats.
8. The final decision and validation details are stored in the database.
9. The dashboard displays the validation outcome.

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
Semantic Classification
     |
     v
Database Checklist
     |
     v
Extension Validation
     |
     v
Validation Result
     |
     v
Streamlit Dashboard
```

## 📋 Validation Categories

The initial checklist includes:

- Resume
- NOC
- Academic Transcript
- Marksheet
- Degree / Provisional Certificate
- Identity Proof
- Experience / Internship Certificate

Permitted extensions are maintained in the SQLite `Requirements` table, allowing checklist rules to be modified without hardcoding every category into the validation service.

## 💻 Installation & Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Git

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd DOCVERIFY
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Start the FastAPI backend

```bash
uv run uvicorn main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

### 4. Start the Streamlit frontend

Open another terminal:

```bash
uv run streamlit run frontend.py
```

The dashboard will be available at:

`http://localhost:8501`

## 📊 Validation Results

| Decision | Meaning |
|---|---|
| `matched` | Document category and extension accepted |
| `needs_review` | Classification is uncertain or requires manual verification |
| `invalid` | Document does not satisfy the configured validation rules |
| `processing_failed` | An unexpected error occurred during validation |

The dashboard displays validation counts, recent activity, detected categories, semantic similarity scores, and validation reasons.

## ⚠️ Current Limitations

DOCVERIFY is currently a filename-based semantic classification and file-format validation MVP.

- Classification is based on filenames, not document contents.
- Similarity scores are cosine similarity values, not calibrated probabilities.
- The system does not yet verify the actual information contained in PDFs or DOCX files.
- OCR and scanned-document processing are not implemented.
- Uploaded documents and the SQLite database are currently stored locally.

A `matched` result therefore indicates that the filename classification and configured extension checks passed; it does not establish the authenticity or correctness of the document's contents.

## 🔮 Future Scope

- PDF and DOCX text extraction.
- Content-based document verification.
- OCR for scanned documents and images.
- Configurable semantic classification thresholds.
- More advanced validation rules.
- Detailed validation reports.
- Authentication and role-based access.
- Cloud deployment and scalable storage.

## 👨‍💻 Author

Developed as a practical project exploring Python backend engineering, NLP-based semantic matching, database-driven automation, and document validation.

---

**DOCVERIFY — Making document validation smarter and more automated.**