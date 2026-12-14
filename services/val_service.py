
import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement
from services.filename_match import match_filename
from services.document_reader import read_document
from services.semantic_match import match_document

logger = logging.getLogger(__name__)


def get_allowed_extensions(requirement: Requirement) -> list[str]:
    """Read and normalise allowed extensions from the database."""

    try:
        extensions = json.loads(
            requirement.allowed_extensions or "[]"
        )

        if not isinstance(extensions, list):
            return []

        return [
            (
                str(ext).casefold().strip()
                if str(ext).strip().startswith(".")
                else f".{str(ext).casefold().strip()}"
            )
            for ext in extensions
            if str(ext).strip()
        ]

    except (json.JSONDecodeError, TypeError):
        logger.exception(
            "Invalid allowed_extensions for %s",
            requirement.name,
        )
        return []


def find_requirement(
    requirements: list[Requirement],
    category: str,
) -> Requirement | None:
    """Find a checklist requirement without case sensitivity."""

    return next(
        (
            item for item in requirements
            if item.name.casefold() == category.casefold()
        ),
        None,
    )


def validate_uploaded_file(file_id: str, file_path: str):
    """
    Hybrid document validation.

    1. Check file integrity.
    2. Attempt deterministic filename matching.
    3. If filename matching is inconclusive, use semantic matching.
    4. Validate the extension against the detected category.
    5. Save the validation result.

    NOC is handled exclusively through filename matching.
    """

    logger.info("Starting validation: %s", file_id)

    with Session(engine) as session:

        try:
            # 1. Fetch uploaded file record.
            db_file = session.get(UploadedFile, file_id)

            if db_file is None:
                logger.error("File record not found: %s", file_id)
                return

            db_file.status = "processing"
            session.add(db_file)
            session.commit()

            path = Path(file_path)

            extension = (
                db_file.extension or path.suffix
            ).casefold().strip()

            if extension and not extension.startswith("."):
                extension = f".{extension}"

            detected_type = None
            suggested_type = None
            matched_alias = None

            confidence = None
            validation_method = None

            allowed_extensions = []
            matches = []
            document_metadata = None

            decision = "needs_review"
            reason = ""

            # 2. File integrity checks.
            if not path.is_file():
                decision = "invalid"
                reason = "Uploaded file is missing."

            elif path.stat().st_size == 0:
                decision = "invalid"
                reason = "Uploaded file is empty."

            else:
                # 3. Fetch configured checklist requirements.
                requirements = session.exec(
                    select(Requirement)
                ).all()

                requirement_names = [
                    requirement.name
                    for requirement in requirements
                ]

                # 4. Deterministic filename matching first.
                detected_type, matched_alias = match_filename(
                    db_file.original_filename,
                    requirement_names,
                )

                if detected_type is not None:

                    validation_method = "filename"
                    suggested_type = detected_type

                    logger.info(
                        "Filename matched %s for file %s",
                        detected_type,
                        file_id,
                    )

                else:
                    # 5. Filename inconclusive: semantic fallback.
                    logger.info(
                        "Filename inconclusive; trying semantic "
                        "matching for file %s",
                        file_id,
                    )

                    try:
                        document_metadata = read_document(
                            str(path)
                        )

                    except (FileNotFoundError, ValueError, OSError) as exc:
                        document_metadata = None
                        reason = (
                            f"Document text extraction unavailable: {exc}"
                        )

                    if document_metadata is not None:
                        semantic_result = match_document(
                            extracted_text=document_metadata["text"],
                            filename=db_file.original_filename,
                            requirement_names=requirement_names,
                        )

                        validation_method = "semantic"

                        detected_type = semantic_result["detected_type"]
                        suggested_type = semantic_result["suggested_type"]

                        confidence = semantic_result["best_similarity"]
                        matches = semantic_result["matches"]

                        decision = semantic_result["decision"]
                        reason = semantic_result["reason"]

                # 6. Validate category-specific extension.
                category_to_validate = (
                    detected_type
                    if detected_type is not None
                    else suggested_type
                )

                if category_to_validate is not None:
                    requirement = find_requirement(
                        requirements,
                        category_to_validate,
                    )

                    if requirement is None:
                        detected_type = None
                        decision = "needs_review"
                        reason = "Matching checklist entry not found."

                    else:
                        allowed_extensions = get_allowed_extensions(
                            requirement
                        )

                        if decision == "matched":
                            if extension not in allowed_extensions:
                                decision = "invalid"
                                reason = (
                                    f"{extension} is not an allowed "
                                    f"format for {requirement.name}."
                                )

                            else:
                                reason = (
                                    f"{reason} "
                                    f"Extension {extension} is allowed."
                                )

            # 7. Store complete validation details.
            validation_details = {
                "validation_method": validation_method,
                "matched_alias": matched_alias,
                "suggested_type": suggested_type,
                "extension": extension,
                "allowed_extensions": allowed_extensions,
                "similarity": confidence,
                "matches": matches,
                "document_metadata": (
                    {
                        "filename": document_metadata["filename"],
                        "extension": document_metadata["extension"],
                        "characters": document_metadata["characters"],
                        "empty": document_metadata["empty"],
                    }
                    if document_metadata is not None
                    else None
                ),
                "reason": reason,
            }

            validation = ValResult(
                file_id=file_id,
                detected_type=detected_type,
                confidence=confidence,
                decision=decision,
                reasons=json.dumps(validation_details),
            )

            db_file.status = decision

            session.add(validation)
            session.add(db_file)
            session.commit()

            logger.info(
                "Validation completed: file=%s method=%s "
                "category=%s decision=%s score=%s",
                file_id,
                validation_method,
                detected_type,
                decision,
                confidence,
            )

        except Exception:
            session.rollback()

            logger.exception(
                "Validation failed for file %s",
                file_id,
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
                    file_id,
                )
