# DocVerify architecture

## System overview

```mermaid
flowchart LR
    User[User browser] --> UI[Streamlit frontend]
    UI -->|HTTP upload and status requests| API[FastAPI API]
    UI -->|read-only SQL queries| DB[(SQLite database)]
    API -->|upload metadata and final result| DB
    API --> Files[(Persistent uploaded files)]
    API --> Route{Requirement extension route}
    Route -->|Document| Extract[PDF or DOCX extraction; image OCR as needed]
    Extract --> DocEvidence[Filename and document content evidence]
    Route -->|Visual only| Vision[Local SigLIP vision encoder]
    Vision --> Compare[Compare with persisted text embeddings]
    DocEvidence --> Reconcile[Shared evidence reconciliation]
    Compare --> Reconcile
    Reconcile -->|matched / needs_review / invalid| DB
    DB --> UI
```

Streamlit submits uploads to FastAPI and reads persisted history from SQLite in read-only mode. FastAPI stores the original bytes under a generated private filename. Validation work is scheduled as an in-process FastAPI background task.

## Validation pipeline

```mermaid
flowchart TD
    Upload[POST /upload] --> Gate[Filename, allowed extension, and file signature checks]
    Gate --> Record[Persist upload record and bytes]
    Record --> Name[Filename aliases; semantic fallback if unresolved]
    Name --> Target{Target established and requirement found?}
    Target -->|No or ambiguous| Review[needs_review]
    Target -->|Yes| Allow{Target extension allowed?}
    Allow -->|No| RouteEvidence[Record disallowed-extension evidence]
    Allow -->|Yes| Workflow{Configured workflow}
    Workflow -->|Document route| Text[Extract text from PDF or DOCX]
    Text --> OCR{Scanned or image evidence?}
    OCR -->|Yes| Tesseract[Tesseract OCR]
    OCR -->|No| Content[Content cues and semantic content evidence]
    Tesseract --> Content
    Workflow -->|Visual-only route| Visual[SigLIP image embedding and text-cache comparison]
    Content --> Reconcile[Evidence reconciliation]
    Visual --> Reconcile
    RouteEvidence --> Reconcile
    Reconcile --> Decision[Persist final result and upload status]
```

Document workflows use extracted text and, where necessary, OCR before reconciliation. Visual-only workflows bypass document text extraction and compare a normalized image embedding with cached normalized text embeddings for eligible requirements. Filename evidence identifies a candidate target; it does not replace content or visual evidence. The shared reconciler decides and persists the outcome. Requirement schemas evaluated by the Phase 2C registry are diagnostic only and are not authoritative for final decisions.

## Visual classification pipeline

```mermaid
flowchart LR
    Image[Allowed visual-only image] --> Processor[Checkpoint image processor]
    Processor --> Encoder[Local SigLIP vision tower]
    Encoder -->|768-dimensional normalized vector| Similarity[Cosine similarity]
    Cache[(Validated text_embeddings.json)] --> Similarity
    Similarity --> Rankings[Rank eligible requirements]
    Rankings --> Reconcile[Shared evidence reconciliation]
```

The model ID is `google/siglip2-base-patch16-224`, pinned to revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. The API loads the extracted vision artifact once during startup with local-only loading; it does not download that artifact or reload it for each upload. A missing artifact leaves visual evidence unavailable. The text cache is checked for model revision, prompt/tokenization metadata, dimensions, and normalized values. Cache generation is an explicit preparation operation, not part of ordinary upload handling.

## Docker deployment

```mermaid
flowchart LR
    Browser[Host browser] -->|127.0.0.1:8501| Frontend[frontend container]
    Frontend -->|http://api:8000| API[api container]
    Frontend -->|read-only| DB[(docverify_database volume)]
    API -->|read/write| DB
    API --> Uploads[(docverify_uploads volume)]
    API --> Models[(docverify_models volume)]
    Prep[prepare_models.sh] -->|pinned downloads and generated artifacts| Models
```

Only Streamlit is published to host loopback. The frontend resolves `api` through Compose DNS. SQLite, uploads, and all model/Hugging Face cache artifacts are separate named volumes. Both services run as the unprivileged `docverify` image user, with read-only container roots, temporary `/tmp`, dropped capabilities, and bounded JSON-file logs. Compose health-checks FastAPI `/health` and Streamlit `/_stcore/health`, and starts the frontend after the API is healthy.

## Database relationships

```mermaid
erDiagram
    Requirements {
        int id PK
        string name
        text allowed_extensions
    }
    UploadedFile {
        string id PK
        string original_filename
        string stored_filename
        string extension
        string storage_path
        string status
        datetime uploaded_at
    }
    ValResults {
        int id PK
        string file_id FK
        string detected_type
        float confidence
        string decision
        text reasons
        datetime validation_time
    }
    UploadedFile ||--o{ ValResults : has
```

`Requirements` is consulted dynamically and has no foreign-key relation to a result: it is configuration rather than an immutable versioned decision record. `ValResults.file_id` references `UploadedFile.id`. Upload bytes live in the upload volume; the database stores their generated path and metadata.
