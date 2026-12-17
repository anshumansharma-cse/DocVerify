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


def _persist_result(
    session: Session,
    file_id: str,
    *,
    detected_type: str | None,
    confidence: float | None,
    decision: str,
    reasons: str,
) -> None:
    """Update the latest result for an upload instead of duplicating job rows."""
    result = session.exec(
        select(ValResult)
        .where(ValResult.file_id == file_id)
        .order_by(ValResult.id.desc())
    ).first()
    if result is None:
        result = ValResult(
            file_id=file_id,
            detected_type=detected_type,
            confidence=confidence,
            decision=decision,
            reasons=reasons,
        )
    result.detected_type = detected_type
    result.confidence = confidence
    result.decision = decision
    result.reasons = reasons
    session.add(result)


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
            doc_info = None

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

                # 4. Every category, including NOC, follows the same pipeline.
                # Filename matching identifies/suggests a category; it never
                # bypasses document extraction or content-based validation.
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

                    except Exception:

                        logger.exception(
                            "Semantic filename matching failed for %s",
                            file_id,
                        )

                        detected_type = None
                        decision = "needs_review"

                        reason = "Semantic filename matching could not be completed."
                        requirement_evaluation = {
                            "error": "Semantic filename matching failed.",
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
                    extraction_status = doc_info.get("status", "unreadable")
                    extracted_text = doc_info.get("text", "")
                    if extracted_text:
                        try:
                            content_result = classify_document_content(
                                text=extracted_text,
                                requirement_names=requirement_names,
                            )
                        except Exception:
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
                                "reason": "Content identification could not be completed.",
                            }
                            requirement_evaluation = {
                                "error": "Content identification failed.",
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
                        if extraction_status != "ok" and decision != "invalid":
                            detected_type = None
                            decision = "needs_review"
                            reason = (
                                doc_info.get("error")
                                or "Document extraction was incomplete or uncertain; manual review is required."
                            )
                    else:
                        content_result = {
                            "content_detected_type": None,
                            "content_suggested_type": None,
                            "content_method": None,
                            "content_similarity": None,
                            "ambiguity_margin": None,
                            "matched_cues": [],
                            "matches": [],
                            "reason": doc_info.get("error") or "No readable document text was extracted.",
                        }
                        if decision != "invalid":
                            detected_type = None
                            decision = "needs_review"
                            reason = content_result["reason"]
                        requirement_evaluation = {
                            "error": f"Content extraction status: {extraction_status}.",
                        }

                    content_validation = {
                        "executed": True,
                        "extraction_status": extraction_status,
                        "characters": doc_info.get("characters", len(extracted_text)),
                        "word_count": doc_info.get("word_count", len(extracted_text.split())),
                        "source_format": doc_info.get("source_format"),
                        "extraction_method": doc_info.get("method"),
                        "ocr_used": doc_info.get("ocr_used", False),
                        "ocr_confidence": doc_info.get("ocr_confidence"),
                        "page_count": doc_info.get("page_count"),
                        "pages": doc_info.get("pages", []),
                        "extraction_warnings": doc_info.get("warnings", []),
                        "extraction_error": doc_info.get("error"),
                        "content_detected_type": content_result.get("content_detected_type"),
                        "content_suggested_type": content_result.get("content_suggested_type"),
                        "content_method": content_result.get("content_method"),
                        "content_similarity": content_result.get("content_similarity"),
                        "ambiguity_margin": content_result.get("ambiguity_margin"),
                        "matched_cues": content_result.get("matched_cues", []),
                        "content_matches": content_result.get("matches", []),
                        "content_reason": content_result.get("reason"),
                    }
                    if extraction_status == "extraction_failed" and decision != "invalid":
                        detected_type = None
                        decision = "processing_failed"
                        reason = "Document extraction failed unexpectedly."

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
                            except Exception:
                                logger.exception(
                                    "Requirement evaluation failed for %s",
                                    file_id,
                                )
                                requirement_evaluation = {
                                    "error": "Requirement evaluation could not be completed.",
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
                "extraction": (
                    {
                        "method": doc_info.get("method"),
                        "status": doc_info.get("status"),
                        "source_format": doc_info.get("source_format"),
                        "ocr_used": doc_info.get("ocr_used", False),
                        "ocr_confidence": doc_info.get("ocr_confidence"),
                        "warnings": doc_info.get("warnings", []),
                    }
                    if doc_info is not None
                    else None
                ),
                "content_validation": content_validation,
                "requirement_evaluation": requirement_evaluation,
            }

            _persist_result(
                session,
                file_id,
                detected_type=detected_type,
                confidence=similarity,
                decision=decision,
                reasons=json.dumps(validation_details),
            )

            db_file.status = decision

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
                    _persist_result(
                        session,
                        file_id,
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
                    session.commit()

            except Exception:

                session.rollback()

                logger.exception(
                    "Could not update failure status for %s",
                    file_id,
                )
