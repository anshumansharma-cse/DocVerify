
# File Validation Automation

import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement
from services.filename_match import match_filename

logger = logging.getLogger(__name__)


def get_allowed_extensions(requirement: Requirement) -> list[str]:
    """Read allowed extensions from the database checklist."""

    try:
        extensions = json.loads(
            requirement.allowed_extensions or "[]"
        )

        if not isinstance(extensions, list):
            return []

        return [
            str(ext).casefold().strip()
            for ext in extensions
        ]

    except (json.JSONDecodeError, TypeError):
        logger.exception(
            "Invalid allowed_extensions for %s",
            requirement.name
        )
        return []


def validate_uploaded_file(file_id: str, file_path: str):
    """
    Validate uploaded documents using filename and extension only.

    No document reading.
    No text extraction.
    No semantic classification.
    """

    logger.info("Starting filename validation: %s", file_id)

    with Session(engine) as session:

        db_file = None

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
            ).casefold()

            detected_type = None
            matched_alias = None
            allowed_extensions = []

            decision = "needs_review"
            reason = ""

            # 2. Check file existence and size.
            if not path.is_file():
                decision = "invalid"
                reason = "Uploaded file is missing."

            elif path.stat().st_size == 0:
                decision = "invalid"
                reason = "Uploaded file is empty."

            else:
                # 3. Fetch checklist requirements.
                requirements = session.exec(
                    select(Requirement)
                ).all()

                requirement_names = [
                    requirement.name
                    for requirement in requirements
                ]

                # 4. Match filename against checklist.
                detected_type, matched_alias = match_filename(
                    db_file.original_filename,
                    requirement_names
                )

                if detected_type is None:
                    decision = "needs_review"
                    reason = (
                        "Filename does not match any configured "
                        "document category."
                    )

                else:
                    requirement = next(
                        (
                            item for item in requirements
                            if item.name.casefold()
                            == detected_type.casefold()
                        ),
                        None
                    )

                    if requirement is None:
                        decision = "needs_review"
                        reason = "Matching checklist entry not found."

                    else:
                        # 5. Check extension against that category.
                        allowed_extensions = get_allowed_extensions(
                            requirement
                        )

                        if extension not in allowed_extensions:
                            decision = "invalid"
                            reason = (
                                f"{extension} is not an allowed format "
                                f"for {requirement.name}."
                            )

                        else:
                            decision = "matched"
                            reason = (
                                f"Filename matched {requirement.name} "
                                f"using the term '{matched_alias}'. "
                                f"Extension {extension} is allowed."
                            )

            # 6. Save validation result.
            validation_details = {
                "validation_method": "filename",
                "matched_alias": matched_alias,
                "extension": extension,
                "allowed_extensions": allowed_extensions,
                "reason": reason,
            }

            validation = ValResult(
                file_id=file_id,
                detected_type=detected_type,
                confidence=None,
                decision=decision,
                reasons=json.dumps(validation_details),
            )

            db_file.status = decision

            session.add(validation)
            session.add(db_file)
            session.commit()

            logger.info(
                "Validation completed: file=%s category=%s decision=%s",
                file_id,
                detected_type,
                decision,
            )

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
