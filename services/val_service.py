
import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement

from services.filename_match import match_filename
from services.semantic_match import match_filename_semantically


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
            ext if ext.startswith(".") else f".{ext}"
            for item in extensions
            if (ext := str(item).casefold().strip())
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
    """Find a checklist category without case sensitivity."""

    return next(
        (
            item for item in requirements
            if item.name.casefold() == category.casefold()
        ),
        None,
    )


def validate_uploaded_file(file_id: str, file_path: str):
    """
    Hybrid filename validation.

    1. Check file integrity.
    2. Attempt rule-based filename matching.
    3. If inconclusive, attempt semantic filename matching.
    4. Validate the identified category's allowed extension.
    5. Save the validation result.

    This stage uses filenames only.
    Document contents are NOT read or extracted.
    """

    logger.info("Starting validation: %s", file_id)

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
            ).casefold().strip()

            if extension and not extension.startswith("."):
                extension = f".{extension}"

            detected_type = None
            suggested_type = None

            matched_alias = None
            validation_method = None

            similarity = None
            matches = []
            allowed_extensions = []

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

                # 3. Fetch configured checklist categories.
                requirements = session.exec(
                    select(Requirement)
                ).all()

                requirement_names = [
                    requirement.name
                    for requirement in requirements
                ]

                # 4. First attempt: rule-based filename matching.
                detected_type, matched_alias = match_filename(
                    db_file.original_filename,
                    requirement_names,
                )

                if detected_type is not None:

                    validation_method = "filename_rules"
                    suggested_type = detected_type

                    # FIX: A successful rule match is a confirmed match.
                    decision = "matched"

                    reason = (
                        f"Filename matched {detected_type} "
                        f"using the term '{matched_alias}'."
                    )

                    logger.info(
                        "Rule-based filename match: %s for %s",
                        detected_type,
                        file_id,
                    )

                else:

                    # 5. Fallback: semantic filename matching.
                    logger.info(
                        "Rule-based matching inconclusive. "
                        "Trying semantic filename matching: %s",
                        file_id,
                    )

                    validation_method = "filename_semantic"

                    try:
                        semantic_result = match_filename_semantically(
                            filename=db_file.original_filename,
                            requirement_names=requirement_names,
                        )

                        detected_type = semantic_result.get(
                            "detected_type"
                        )

                        suggested_type = semantic_result.get(
                            "suggested_type"
                        )

                        similarity = semantic_result.get(
                            "best_similarity"
                        )

                        matches = semantic_result.get(
                            "matches", []
                        )

                        decision = semantic_result.get(
                            "decision",
                            "needs_review",
                        )

                        reason = semantic_result.get(
                            "reason",
                            "Semantic filename matching completed.",
                        )

                    except Exception as exc:

                        logger.exception(
                            "Semantic filename matching failed for %s",
                            file_id,
                        )

                        detected_type = None
                        decision = "needs_review"

                        reason = (
                            "Semantic filename matching could not "
                            f"be completed: {exc}"
                        )

                # 6. Category-specific extension validation.
                # Only a confirmed category gets a final
                # extension pass/fail decision.

                if detected_type is not None:

                    requirement = find_requirement(
                        requirements,
                        detected_type,
                    )

                    if requirement is None:

                        detected_type = None
                        decision = "needs_review"

                        reason = (
                            "Identified category does not exist "
                            "in the configured checklist."
                        )

                    else:

                        allowed_extensions = get_allowed_extensions(
                            requirement
                        )

                        if not allowed_extensions:

                            decision = "needs_review"

                            reason = (
                                f"No valid extension allowlist is "
                                f"configured for {requirement.name}. "
                                "Manual review required."
                            )

                        elif extension not in allowed_extensions:

                            decision = "invalid"

                            reason = (
                                f"{extension} is not an allowed format "
                                f"for {requirement.name}. "
                                f"Allowed formats: "
                                f"{', '.join(allowed_extensions)}."
                            )

                        elif decision == "matched":

                            reason = (
                                f"{reason} "
                                f"Extension {extension} is allowed."
                            )

                elif suggested_type is not None:

                    # Tentative semantic suggestion:
                    # Show its allowlist but do not evaluate
                    # the extension as a final pass/fail.

                    requirement = find_requirement(
                        requirements,
                        suggested_type,
                    )

                    if requirement is not None:
                        allowed_extensions = get_allowed_extensions(
                            requirement
                        )

                elif not reason:

                    decision = "needs_review"

                    reason = (
                        "Unable to identify a document category "
                        "from the filename. Manual review required."
                    )

            # 7. Save validation details.
            validation_details = {
                "validation_method": validation_method,
                "matched_alias": matched_alias,
                "suggested_type": suggested_type,
                "extension": extension,
                "allowed_extensions": allowed_extensions,
                "similarity": similarity,
                "matches": matches,
                "reason": reason,
            }

            validation = ValResult(
                file_id=file_id,
                detected_type=detected_type,
                confidence=similarity,
                decision=decision,
                reasons=json.dumps(validation_details),
            )

            db_file.status = decision

            session.add(validation)
            session.add(db_file)
            session.commit()

            logger.info(
                "Validation completed: "
                "file=%s method=%s category=%s "
                "decision=%s similarity=%s",
                file_id,
                validation_method,
                detected_type,
                decision,
                similarity,
            )

        except Exception:

            session.rollback()

            logger.exception(
                "Validation failed for file %s",
                file_id,
            )

            try:
                db_file = session.get(
                    UploadedFile,
                    file_id,
                )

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
