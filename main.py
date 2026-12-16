
# File Validation Automation

import logging
import json
import shutil
import shortuuid
import uvicorn

from pathlib import Path

from fastapi import (
    FastAPI, UploadFile, File, HTTPException,
    Depends, BackgroundTasks
)

from sqlmodel import Session, select

from database import get_session
from models import UploadedFile, Requirement
from services.val_service import validate_uploaded_file


app = FastAPI(
    title="File Validation",
    description="File Validation Automation API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# Upload directory
UPLOAD_DIR = Path("storage/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# Fetch globally allowed extensions from DB checklist
def get_allowed_extensions(session: Session) -> set[str]:
    """Fetch and normalize globally allowed extensions from the DB checklist."""
    requirements = session.exec(
        select(Requirement)
    ).all()

    allowed_extensions = set()

    for requirement in requirements:
        try:
            extensions = json.loads(requirement.allowed_extensions or "[]")
        except (json.JSONDecodeError, TypeError):
            logging.exception(
                "Invalid allowed_extensions for requirement %s",
                requirement.name,
            )
            continue

        if not isinstance(extensions, list):
            logging.warning(
                "allowed_extensions for requirement %s must be a list",
                requirement.name,
            )
            continue

        for item in extensions:
            extension = str(item).casefold().strip()
            if extension:
                allowed_extensions.add(
                    extension if extension.startswith(".") else f".{extension}"
                )

    return allowed_extensions


# Root endpoint
@app.get("/")
def root():
    return {
        "Purpose": "File Validation Automation API",
        "Instructions": "Visit /docs to explore API endpoints"
    }


# Upload endpoint
@app.post("/upload")
def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session: Session = Depends(get_session)
):

    # Extract file extension
    extension = Path(file.filename).suffix.lower()

    # Validate against DB checklist
    allowed_extensions = get_allowed_extensions(session)

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    # Generate unique file ID
    file_id = shortuuid.ShortUUID().random(length=12)

    # Save uploaded file
    stored_filename = file_id + extension
    file_path = UPLOAD_DIR / stored_filename

    try:
        # 1. Local storage
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. Create database record
        db_file = UploadedFile(
            id=file_id,
            original_filename=file.filename,
            stored_filename=stored_filename,
            extension=extension,
            storage_path=str(file_path),
            status="uploaded"
        )

        # 3. Commit to SQLite
        session.add(db_file)
        session.commit()
        session.refresh(db_file)

        # 4. Trigger automated validation
        background_tasks.add_task(
            validate_uploaded_file,
            file_id,
            str(file_path)
        )

        return {
            "message": "File uploaded successfully",
            "file_id": file_id,
            "original_filename": file.filename,
            "stored_filename": stored_filename,
            "extension": extension,
            "status": "uploaded"
        }

    except Exception as e:
        session.rollback()

        # Remove stored file if upload fails
        file_path.unlink(missing_ok=True)

        logging.exception("Upload failed")

        raise HTTPException(
            status_code=500,
            detail="File not uploaded"
        )

    finally:
        file.file.close()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
