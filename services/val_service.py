
import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement
from services.semantic_match import match_document
from services.document_reader import read_document

logger = logging.getLogger(__name__)


# Recognise obvious document types from filenames.
# This is a conflict check, not the primary classifier.
FILENAME_HINTS = {
    "Resume": [
        "resume", "cv", "curriculum vitae"
    ],
    "NOC": [
        "noc", "no objection"
    ],
    "Academic Transcript": [
        "transcript", "academic record"
    ],
    "Marksheet": [
        "marksheet", "mark sheet", "statement of marks"
    ],
    "Degree / Provisional Certificate": [
        "degree", "provisional certificate"
    ],
    "Identity Proof": [
        "identity", "aadhaar", "aadhar", "passport", "pan card"
    ],
    "Experience / Internship Certificate": [
        "experience certificate",
        "internship certificate",
        "employment certificate"
    ],
}


def get_filename_hint(filename: str):
    """Identify an obvious category hint from the filename."""

    name = Path(filename).stem.lower().replace("_", " ").replace("-", " ")

    for category, keywords in FILENAME_HINTS.items():
        if any(keyword in name for keyword in keywords):
            return category

    return None


def validate_uploaded_file(file_id: str, file_path: str):

    print(f"Starting validation: {file_id}")

    with Session(engine) as session:

        db_file = None

        try:
            # Stage 1: Fetch uploaded file
            db_file = session.get(UploadedFile, file_id)

            if db_file is None:
                logger.error("File record not found: %s", file_id)
                return

            db_file.status = "processing"
            session.add(db_file)
            session.commit()

            path = Path(file_path)

            detected_type = None
            confidence = 0.0
            requirement = None
            allowed_extensions = []

            semantic_details = {}
            document_details = {}

            reason = ""
            decision = "needs_review"

            extension = (db_file.extension or path.suffix).lower()

            # Stage 2: File precheck
            if not path.is_file() or path.stat().st_size == 0:

                decision = "invalid"
                reason = "File is missing or empty."

                document_details = {
                    "extraction_status": "failed",
                    "message": reason
                }

            else:

                # Stage 3: Extract document content
                extracted_text = ""

                if extension in [".pdf", ".docx"]:

                    try:
                        document = read_document(str(path))

                        extracted_text = document.get("text", "") or ""

                        document_details = {
                            "extraction_status": (
                                "success" if extracted_text.strip()
                                else "empty"
                            ),
                            "characters": len(extracted_text),
                            "filename": db_file.original_filename
                        }

                    except Exception as extraction_error:

                        document_details = {
                            "extraction_status": "failed",
                            "error": str(extraction_error)
                        }

                        logger.exception(
                            "Document extraction failed: %s",
                            file_id
                        )

                else:

                    document_details = {
                        "extraction_status": "not_supported",
                        "message": (
                            "Content extraction is currently supported "
                            "only for PDF and DOCX files."
                        )
                    }

                # Stage 4: Semantic classification
                if extracted_text.strip():

                    result = match_document(
                        extracted_text=extracted_text,
                        filename=db_file.original_filename
                    )

                else:

                    result = {
                        "detected_type": None,
                        "decision": "needs_review",
                        "best_similarity": 0.0,
                        "matches": [],
                        "match_method": "content"
                    }

                detected_type = result.get("detected_type")
                confidence = float(
                    result.get("best_similarity") or 0.0
                )

                semantic_details = {
                    "matches": result.get("matches", []),
                    "match_method": result.get(
                        "match_method", "content"
                    )
                }

                # Stage 5: Compare filename and content predictions
                filename_hint = get_filename_hint(
                    db_file.original_filename
                )

                semantic_details["filename_hint"] = filename_hint
                semantic_details["content_prediction"] = detected_type

                # Stage 6: Fetch checklist requirements
                requirements = session.exec(
                    select(Requirement)
                ).all()

                requirement = next(
                    (
                        r for r in requirements
                        if detected_type
                        and r.name.casefold() == detected_type.casefold()
                    ),
                    None
                )

                # Stage 7: Apply validation rules

                if not extracted_text.strip():

                    decision = "needs_review"
                    reason = (
                        "Document content could not be extracted. "
                        "Manual review required."
                    )

                elif not detected_type or requirement is None:

                    decision = "needs_review"
                    reason = (
                        "Document category could not be confidently "
                        "identified."
                    )

                elif (
                    filename_hint is not None
                    and filename_hint.casefold() != detected_type.casefold()
                ):

                    decision = "needs_review"
                    reason = (
                        f"Filename suggests {filename_hint}, but document "
                        f"content suggests {detected_type}. "
                        "Category mismatch requires manual review."
                    )

                else:

                    try:
                        allowed_extensions = [
                            ext.lower()
                            for ext in json.loads(
                                requirement.allowed_extensions or "[]"
                            )
                        ]

                    except (json.JSONDecodeError, TypeError):
                        allowed_extensions = []

                    if extension not in allowed_extensions:

                        decision = "invalid"
                        reason = (
                            f"{extension} is not an allowed format for "
                            f"{requirement.name}."
                        )

                    elif result.get("decision") == "matched":

                        decision = "matched"
                        reason = (
                            "Document category identified from content, "
                            "filename is consistent, and file format "
                            "is accepted."
                        )

                    else:

                        decision = "needs_review"
                        reason = (
                            "Semantic classification requires manual review."
                        )

            # Stage 8: Save validation result
            validation = ValResult(
                file_id=file_id,
                detected_type=detected_type,
                confidence=confidence,
                decision=decision,
                reasons=json.dumps({
                    "semantic_result": semantic_details,
                    "document_reading": document_details,
                    "extension": extension,
                    "allowed_extensions": allowed_extensions,
                    "checklist_match": (
                        requirement.name if requirement else None
                    ),
                    "reason": reason
                })
            )

            db_file.status = decision

            session.add(validation)
            session.add(db_file)
            session.commit()

            print(f"Validation completed: {decision}")
            print(f"Detected category: {detected_type}")
            print(f"Reason: {reason}")

        except Exception:

            session.rollback()

            logger.exception(
                "Validation failed for file %s",
                file_id
            )

            try:
                db_file = session.get(UploadedFile, file_id)

                if db_file:
                    db_file.status = "processing_failed"
                    session.add(db_file)
                    session.commit()

            except Exception:
                session.rollback()

                logger.exception(
                    "Could not update failure status for %s",
                    file_id
                )
