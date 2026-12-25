# main

import json
import logging
import os
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import shortuuid
import uvicorn

from fastapi import (
    FastAPI, UploadFile, File, HTTPException,
    Depends, BackgroundTasks,
)

from sqlmodel import Session, select

from database import engine, fail_interrupted_uploads, get_session, init_db
from models import UploadedFile, Requirement, ValResult
from services.requirement_routing import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    globally_allowed_extensions,
    supported_upload_extension,
)
from services.val_service import validate_uploaded_file
from services.visual_encoder import VisualEncoderService
from settings import UPLOAD_DIR, VISUAL_MODEL_DIR


UPLOAD_CHUNK_SIZE = 1024 * 1024
logger = logging.getLogger(__name__)


def _initialize_visual_encoder(app: FastAPI) -> None:
    if getattr(app.state, "visual_encoder_initialized", False):
        return

    app.state.visual_encoder_initialized = True
    app.state.visual_encoder = None
    if not VISUAL_MODEL_DIR.is_dir():
        logger.warning(
            "Optional SigLIP vision encoder is unavailable because its local artifact is missing; "
            "the API will continue without visual inference."
        )
        return

    try:
        app.state.visual_encoder = VisualEncoderService(VISUAL_MODEL_DIR)
    except Exception:
        logger.exception(
            "Could not load the optional SigLIP vision encoder; "
            "the API will continue without visual inference."
        )
        return

    logger.info("Optional SigLIP vision encoder loaded.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    UPLOAD_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        UPLOAD_DIR.chmod(0o700)
    except OSError:
        logging.warning("Could not restrict permissions on the upload directory.")
    fail_interrupted_uploads()
    _initialize_visual_encoder(_app)
    yield


app = FastAPI(
    title="File Validation",
    description="File Validation Automation API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


def _safe_original_filename(filename: str | None) -> str:
    """Keep only a bounded basename for metadata and category matching."""
    if not filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    safe_name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if safe_name in {"", ".", ".."} or len(safe_name) > 255:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return safe_name


def _has_expected_file_signature(path: Path, extension: str) -> bool:
    """Check uploaded bytes against the extension without trusting MIME headers."""
    try:
        with path.open("rb") as uploaded:
            header = uploaded.read(4096)

        if extension == ".pdf":
            return b"%PDF-" in header
        if extension == ".docx":
            with zipfile.ZipFile(path) as archive:
                return (
                    "[Content_Types].xml" in archive.namelist()
                    and "word/document.xml" in archive.namelist()
                )
        if extension == ".doc":
            return header.startswith(bytes.fromhex("D0CF11E0A1B11AE1"))
        if extension in {".jpg", ".jpeg"}:
            return header.startswith(b"\xff\xd8\xff")
        if extension == ".png":
            return header.startswith(b"\x89PNG\r\n\x1a\n")
    except (OSError, zipfile.BadZipFile):
        return False
    return False


def _remove_unpersisted_file(file_path: Path | None) -> None:
    if file_path is None:
        return
    try:
        file_path.unlink(missing_ok=True)
    except OSError:
        logging.exception("Could not remove unpersisted upload %s", file_path)


def _mark_upload_failed(session: Session, file_id: str) -> None:
    """Keep a committed upload and record if validation could not be scheduled."""
    try:
        db_file = session.get(UploadedFile, file_id)
        if db_file is None:
            return
        db_file.status = "processing_failed"
        session.add(db_file)
        prior = session.exec(
            select(ValResult)
            .where(ValResult.file_id == file_id)
            .order_by(ValResult.id.desc())
        ).first()
        if prior is not None:
            prior.decision = "processing_failed"
            prior.detected_type = None
            prior.confidence = None
            prior.reasons = json.dumps({
                "reason": "Validation could not be scheduled.",
            })
            session.add(prior)
        else:
            session.add(
                ValResult(
                    file_id=file_id,
                    decision="processing_failed",
                    reasons=json.dumps({
                        "reason": "Validation could not be scheduled.",
                    }),
                )
            )
        session.commit()
    except Exception:
        session.rollback()
        logging.exception(
            "Could not persist upload scheduling failure for %s",
            file_id,
        )


# Fetch globally allowed extensions from DB checklist
def get_allowed_extensions(session: Session) -> set[str]:
    """Fetch the configured union; target-specific validation happens later."""
    requirements = session.exec(
        select(Requirement)
    ).all()
    return globally_allowed_extensions(requirements)


# Root endpoint
@app.get("/")
def root():
    return {
        "Purpose": "File Validation Automation API",
        "Instructions": "Visit /docs to explore API endpoints"
    }


@app.get("/health")
def health():
    """Expose a minimal readiness check without returning internal details."""
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
    except Exception:
        logging.exception("Database health check failed")
        raise HTTPException(status_code=503, detail="Service unavailable") from None
    return {"status": "ok"}


# Upload endpoint
@app.post("/upload")
def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    file_path: Path | None = None
    persisted_file_id: str | None = None
    record_committed = False
    try:
        original_filename = _safe_original_filename(file.filename)
        extension = supported_upload_extension(original_filename)
        if extension not in get_allowed_extensions(session):
            raise HTTPException(status_code=400, detail="Unsupported file format")

        if extension not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported file format")

        upload_root = UPLOAD_DIR.resolve()
        upload_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        file_id = shortuuid.ShortUUID().random(length=12)
        persisted_file_id = file_id
        stored_filename = f"{file_id}{extension}"
        file_path = (upload_root / stored_filename).resolve()
        if file_path.parent != upload_root:
            raise HTTPException(status_code=400, detail="Invalid upload path")

        descriptor = os.open(
            file_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as destination:
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                destination.write(chunk)

        if not _has_expected_file_signature(file_path, extension):
            raise HTTPException(
                status_code=400,
                detail="File content does not match the selected format",
            )

        db_file = UploadedFile(
            id=file_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            extension=extension,
            storage_path=str(file_path),
            status="uploaded",
        )

        session.add(db_file)
        session.commit()
        record_committed = True
        session.refresh(db_file)
        background_tasks.add_task(
            validate_uploaded_file,
            file_id,
            str(file_path),
            getattr(app.state, "visual_encoder", None),
        )

        return {
            "message": "File accepted for validation",
            "file_id": file_id,
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "extension": extension,
            "status": "uploaded",
        }

    except HTTPException:
        session.rollback()
        if record_committed and persisted_file_id is not None:
            _mark_upload_failed(session, persisted_file_id)
        else:
            _remove_unpersisted_file(file_path)
        raise

    except Exception:
        session.rollback()
        if record_committed and persisted_file_id is not None:
            _mark_upload_failed(session, persisted_file_id)
            logging.exception(
                "Upload persisted but validation could not be scheduled for %s",
                persisted_file_id,
            )
            raise HTTPException(
                status_code=500,
                detail="File was stored but validation could not be scheduled",
            ) from None
        else:
            _remove_unpersisted_file(file_path)
        logging.exception("Upload failed")
        raise HTTPException(status_code=500, detail="File not uploaded") from None

    finally:
        file.file.close()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
