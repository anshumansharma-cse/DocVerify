# DOCVERIFY 📁
### Automated Document Validation System

DOCVERIFY is a Python-based document validation system that automates document classification and file-format verification using Natural Language Processing (NLP), semantic similarity, and database-driven validation rules.

The system accepts document uploads through a web interface, extracts text from supported documents, identifies their likely categories using semantic matching, checks uploaded files against predefined requirements, and generates automated validation results.

---

## 🚀 Features

- **Document Upload:** Upload multiple documents through a Streamlit interface.
- **Document Text Extraction:** Extract text from supported PDF and DOCX files.
- **Content-Based Semantic Classification:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to identify document categories based on extracted text.
- **Filename Cross-Checking:** Uses filename hints to identify inconsistencies between filenames and document content.
- **Keyword Matching:** Uses category-specific keywords as additional classification signals.
- **Database-Driven Checklist:** Retrieves document requirements and permitted file extensions from SQLite.
- **Automated Validation:** Checks detected document categories against predefined requirements and permitted formats.
- **Validation Decisions:** Classifies documents into:
  - `matched` — document category and file format accepted.
  - `needs_review` — classification is uncertain or requires manual verification.
  - `invalid` — document fails the configured validation rules.
- **Background Processing:** FastAPI handles uploads and triggers validation tasks in the background.
- **Validation Dashboard:** Displays validation statistics, recent uploads, similarity scores, classification details, and decision explanations.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| ORM | SQLModel |
| NLP / Semantic Matching | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Document Extraction | PDF / DOCX text extraction |
| API Communication | Requests |
| Environment Management | uv |
| Version Control | Git & GitHub |

---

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
├── README.md
│
├── services/
│   ├── __init__.py
│   ├── val_service.py
│   ├── semantic_match.py
│   └── document_reader.py
│
└── storage/
    └── uploads/
```

### Core Components

| File | Responsibility |
|---|---|
| `main.py` | FastAPI backend and document upload endpoint |
| `frontend.py` | Streamlit dashboard and upload interface |
| `database.py` | SQLite database connection and session management |
| `models.py` | SQLModel database table definitions |
| `document_reader.py` | Extracts text from supported documents |
| `semantic_match.py` | Performs semantic document classification |
| `val_service.py` | Executes document validation and stores results |

---

## ⚙️ How It Works

1. A user uploads one or more documents through the Streamlit dashboard.
2. FastAPI receives the uploaded files and stores them locally.
3. File metadata is recorded in the SQLite database.
4. A background validation task is triggered.
5. The document reader extracts text from supported PDF and DOCX files.
6. The semantic matching service analyses extracted content using Sentence Transformers.
7. Filename hints and category-specific keywords provide additional classification signals.
8. The validation service retrieves the corresponding requirements from the database.
9. The uploaded file extension is checked against the permitted formats for the detected category.
10. The final validation decision and supporting details are stored in SQLite.
11. The Streamlit dashboard displays the validation outcome and classification details.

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
PDF / DOCX Text Extraction
    |
    v
Content-Based Semantic Classification
    |
    v
Filename & Keyword Cross-Checks
    |
    v
Database Checklist
    |
    v
Extension Validation
    |
    v
Validation Decision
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

This allows checklist rules and permitted formats to be modified through the database rather than hardcoding every category-specific rule into the validation service.

---

## 🧠 Semantic Classification

DOCVERIFY uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model for semantic similarity-based document classification.

The classification process considers:

- **Content Similarity:** Compares extracted document text with category descriptions.
- **Filename Hints:** Uses filename patterns as supporting classification signals.
- **Keyword Matching:** Identifies category-specific terms within extracted text.

The classification service calculates similarity scores using cosine similarity and combines the available signals to rank potential document categories.

The highest-ranked category is considered the predicted category, subject to the configured classification threshold.

**Note:** Similarity scores are not calibrated probabilities or guarantees of classification accuracy. Classification thresholds are experimental and may require further evaluation using labelled documents.

---

## 💻 Installation & Setup

### Prerequisites

- Python 3.12+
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

Open another terminal in the project directory:

```bash
uv run python -m streamlit run frontend.py
```

The dashboard will be available at:

`http://localhost:8501`

---

## 📊 Validation Results

| Decision | Meaning |
|---|---|
| `matched` | Document category and extension accepted |
| `needs_review` | Classification is uncertain or requires manual verification |
| `invalid` | Document does not satisfy the configured validation rules |
| `processing_failed` | An unexpected error occurred during validation |

The dashboard displays validation counts, recent activity, detected categories, semantic similarity scores, and validation reasons.

---

## ⚠️ Current Limitations

DOCVERIFY is currently an MVP focused on content-based semantic classification and file-format validation.

- Only PDF and DOCX text extraction is supported.
- Scanned PDFs and image files are not yet supported through OCR.
- Classification depends on extracted text quality and the configured category descriptions.
- Similarity scores are cosine similarity values, not calibrated probabilities.
- The system does not verify document authenticity or independently establish the correctness of the information contained in documents.
- Uploaded documents and the SQLite database are currently stored locally.

A `matched` result indicates that the document passed the implemented classification and configured extension checks. It does not establish the authenticity or correctness of the document's contents.

---

## 🔮 Future Scope

- OCR integration for scanned PDFs and image documents.
- Improved multilingual document extraction.
- Configurable semantic classification thresholds.
- More advanced content-based validation rules.
- Detailed downloadable validation reports.
- Authentication and role-based access control.
- Cloud deployment and persistent scalable storage.
- Evaluation using labelled datasets and classification performance metrics.

---

## 👨‍💻 Author

**Anshuman Sharma**

B.Tech — Computer Science and Engineering

GitHub: [anshumanshrma-cse](https://github.com/anshumansharma-cse)

Developed as a practical project exploring Python backend engineering, NLP-based semantic matching, database-driven automation, and document validation.

---

**DOCVERIFY — Making document validation smarter and more automated.**