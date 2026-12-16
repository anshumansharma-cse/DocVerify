# val_service.py
import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement

from services.content_match import classify_document_content
from services.document_reader import read_document
from services.filename_match import find_filename_categories, match_filename
from services.requirement_evaluator import evaluate_requirements
from services.requirement_registry import get_requirement_schema, get_schema_lookup_status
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


def _reconcile_stage1_and_stage2(
    stage1_detected_type: str | None,
    stage1_decision: str,
    stage1_reason: str,
    content_result: dict,
) -> tuple[str | None, str, str]:
    """Conservatively reconcile Stage 1 (filename) and Stage 2A (content) signals."""
    content_detected = content_result.get("content_detected_type")
    content_reason = content_result.get("reason", "")

    if stage1_detected_type is not None:
        if content_detected == stage1_detected_type and stage1_decision == "matched":
            return (
                stage1_detected_type,
                "matched",
                f"{stage1_reason} Content confirmed {content_detected}.",
            )

        if content_detected is not None and content_detected != stage1_detected_type:
            return (
                None,
                "needs_review",
                (
                    f"Filename matched {stage1_detected_type}, but document content "
                    f"identified {content_detected}. Manual review required."
                ),
            )

        if stage1_decision == "needs_review":
            return None, "needs_review", stage1_reason

        return (
            None,
            "needs_review",
            (
                f"Filename matched {stage1_detected_type}, but content identification "
                f"was inconclusive ({content_reason}). Manual review required."
            ),
        )

    if content_detected is not None:
        return (
            None,
            "needs_review",
            (
                f"Content identified {content_detected}, but filename did not "
                "establish the category. Manual review required."
            ),
        )

    return (
        None,
        "needs_review",
        stage1_reason
        or "Unable to identify a document category from filename or content. Manual review required.",
    )


def validate_uploaded_file(file_id: str, file_path: str):
    """
    Two-stage document validation (Stage 1 filename + Stage 2A content identification).

    1. Check file integrity.
    2. Attempt rule-based filename matching.
    3. If inconclusive, attempt semantic filename matching.
    4. Validate the identified filename category's allowed extension.
    5. Run Phase 2A extraction and content identification uniformly for all files.
    6. Reconcile filename and content signals conservatively and save the result.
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
            content_validation = None
            requirement_evaluation = None

            decision = "needs_review"
            reason = ""

            # 2. File integrity checks.
            if not path.is_file():

                decision = "invalid"
                reason = "Uploaded file is missing."
                requirement_evaluation = {
                    "error": "File integrity check failed: file missing.",
                }

            elif path.stat().st_size == 0:

                decision = "invalid"
                reason = "Uploaded file is empty."
                requirement_evaluation = {
                    "error": "File integrity check failed: file empty.",
                }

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

                filename_categories = find_filename_categories(
                    db_file.original_filename,
                    requirement_names,
                )

                if len(filename_categories) > 1:

                    validation_method = "filename_rules"
                    decision = "needs_review"
                    reason = (
                        "Filename matches aliases from multiple document "
                        "categories. Manual review required."
                    )

                elif detected_type is not None:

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
                        requirement_evaluation = {
                            "error": f"Semantic filename matching failed: {exc}",
                        }

                stage1_detected_type = detected_type
                stage1_decision = decision
                stage1_reason = reason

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
                        requirement_evaluation = {
                            "error": "Identified category not found in checklist.",
                        }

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
                            requirement_evaluation = {
                                "error": f"No valid extension allowlist for {requirement.name}.",
                            }

                        elif extension not in allowed_extensions:

                            decision = "invalid"

                            reason = (
                                f"{extension} is not an allowed format "
                                f"for {requirement.name}. "
                                f"Allowed formats: "
                                f"{', '.join(allowed_extensions)}."
                            )
                            requirement_evaluation = {
                                "error": f"Extension {extension} not allowed for {requirement.name}.",
                            }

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
                    requirement_evaluation = {
                        "error": "No document category identified from filename.",
                    }

                # 7. Phase 2A: Content-based document identification.
                # Run on intact files with an identified category even when
                # its extension is invalid, so conflicting content can require review.
                if decision != "invalid" or stage1_detected_type is not None:
                    doc_info = read_document(str(path))
                    if doc_info["status"] != "ok":
                        if decision != "invalid":
                            detected_type = None
                            decision = "needs_review"
                            reason = doc_info["error"] or (
                                "Document content could not be extracted. "
                                "Manual review required."
                            )
                        content_validation = {
                            "executed": True,
                            "extraction_status": doc_info["status"],
                            "characters": doc_info["characters"],
                            "word_count": doc_info["word_count"],
                            "content_detected_type": None,
                            "content_suggested_type": None,
                            "content_method": None,
                            "content_similarity": None,
                            "ambiguity_margin": None,
                            "matched_cues": [],
                            "content_matches": [],
                            "content_reason": reason,
                        }
                        requirement_evaluation = {
                            "error": f"Content extraction failed: {doc_info['status']}",
                        }
                    else:
                        try:
                            content_result = classify_document_content(
                                text=doc_info["text"],
                                requirement_names=requirement_names,
                            )
                        except Exception as exc:
                            logger.exception(
                                "Content identification failed for %s",
                                file_id,
                            )
                            content_result = {
                                "content_detected_type": None,
                                "content_suggested_type": None,
                                "content_method": "content_hybrid",
                                "content_similarity": None,
                                "ambiguity_margin": None,
                                "matched_cues": [],
                                "matches": [],
                                "reason": f"Content identification could not be completed: {exc}",
                            }
                            requirement_evaluation = {
                                "error": f"Content identification failed: {exc}",
                            }

                        content_detected_type = content_result.get(
                            "content_detected_type"
                        )
                        if decision != "invalid" or (
                            stage1_detected_type is not None
                            and content_detected_type is not None
                            and content_detected_type != stage1_detected_type
                        ):
                            detected_type, decision, reason = _reconcile_stage1_and_stage2(
                                stage1_detected_type=stage1_detected_type,
                                stage1_decision=stage1_decision,
                                stage1_reason=stage1_reason,
                                content_result=content_result,
                            )
                        content_validation = {
                            "executed": True,
                            "extraction_status": doc_info["status"],
                            "characters": doc_info["characters"],
                            "word_count": doc_info["word_count"],
                            "content_detected_type": content_result.get("content_detected_type"),
                            "content_suggested_type": content_result.get("content_suggested_type"),
                            "content_method": content_result.get("content_method"),
                            "content_similarity": content_result.get("content_similarity"),
                            "ambiguity_margin": content_result.get("ambiguity_margin"),
                            "matched_cues": content_result.get("matched_cues", []),
                            "content_matches": content_result.get("matches", []),
                            "content_reason": content_result.get("reason"),
                        }

                # 8. Requirement schema diagnostics (Phase 2C is OUT OF SCOPE
                # for the validation decision).
                #
                # Requirement evaluation is NOT part of the current validation
                # workflow. A successful Phase 1 + Phase 2 result must produce
                # `matched` regardless of whether a requirement schema exists,
                # is in draft, or is disabled. Only non-blocking diagnostic
                # metadata is recorded here for the frontend.
                if detected_type is not None and decision != "invalid":
                    schema_lookup = get_schema_lookup_status(detected_type)

                    if schema_lookup["eligible_for_evaluation"]:
                        schema = get_requirement_schema(detected_type, active_only=True)
                        if schema is not None:
                            try:
                                eval_result = evaluate_requirements(
                                    schema=schema,
                                    document_text=doc_info["text"],
                                )
                                requirement_evaluation = eval_result.to_dict()
                            except Exception as exc:
                                logger.exception(
                                    "Requirement evaluation failed for %s",
                                    file_id,
                                )
                                requirement_evaluation = {
                                    "error": f"Requirement evaluation could not be completed: {exc}",
                                    "category": detected_type,
                                }
                        else:
                            requirement_evaluation = {
                                "error": "Active schema not found after eligibility check.",
                                "category": detected_type,
                            }
                    else:
                        # Draft, disabled, or missing schema: record the
                        # lookup status for diagnostics only. This must not
                        # alter the decision.
                        requirement_evaluation = {
                            "schema_lookup": schema_lookup,
                            "category": detected_type,
                        }

            # 9. Save validation details.
            validation_details = {
                "validation_method": validation_method,
                "matched_alias": matched_alias,
                "suggested_type": suggested_type,
                "extension": extension,
                "allowed_extensions": allowed_extensions,
                "similarity": similarity,
                "matches": matches,
                "reason": reason,
                "content_validation": content_validation,
                "requirement_evaluation": requirement_evaluation,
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
                    session.add(
                        ValResult(
                            file_id=file_id,
                            detected_type=None,
                            confidence=None,
                            decision="processing_failed",
                            reasons=json.dumps({
                                "reason": (
                                    "Validation could not be completed due "
                                    "to an internal processing error."
                                ),
                            }),
                        )
                    )
                    session.commit()

            except Exception:

                session.rollback()

                logger.exception(
                    "Could not update failure status for %s",
                    file_id,
                )
