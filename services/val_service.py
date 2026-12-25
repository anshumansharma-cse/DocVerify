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
from services.evidence_reconciliation import (
    EvidenceRecord,
    ReconciliationInput,
    reconcile_evidence,
)
from services.requirement_routing import (
    normalize_extension,
    requirement_routing,
)
from services.semantic_match import match_filename_semantically
from services.visual_match_service import VisualMatchService
from services.visual_categories import get_visual_category_names


logger = logging.getLogger(__name__)


def get_allowed_extensions(requirement: Requirement) -> list[str]:
    """Read and normalise allowed extensions from the database."""
    routing = requirement_routing(requirement)
    if not routing.valid:
        logger.warning(
            "Invalid allowed_extensions for requirement %s: %s",
            requirement.name,
            routing.error,
        )
        return []
    return list(routing.extensions)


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


def validate_uploaded_file(
    file_id: str,
    file_path: str,
    visual_encoder: object | None = None,
):
    """
    Route uploads and persist one decision from the shared evidence reconciler.

    1. Check file integrity.
    2. Attempt rule-based filename matching.
    3. If inconclusive, attempt semantic filename matching.
    4. Validate the identified filename category's allowed extension.
    5. Run only the providers for the selected route.
    6. Reconcile the generated evidence and persist its authoritative result.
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

            extension = normalize_extension(db_file.extension or path.suffix)

            detected_type = None
            suggested_type = None

            matched_alias = None
            validation_method = None

            similarity = None
            matches = []
            allowed_extensions = []
            extension_allowlist_usable = None
            routing_configuration = None
            validation_route = "unresolved"
            extension_allowed = None
            content_validation = None
            requirement_evaluation = None
            doc_info = None
            visual_validation = None
            content_result = {}
            integrity_error = None

            decision = "needs_review"
            reason = ""

            # 2. File integrity checks.
            if not path.is_file():

                decision = "invalid"
                reason = "Uploaded file is missing."
                integrity_error = reason
                requirement_evaluation = {
                    "error": "File integrity check failed: file missing.",
                }

            elif path.stat().st_size == 0:

                decision = "invalid"
                reason = "Uploaded file is empty."
                integrity_error = reason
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

                # NOC follows the same document path as every other document
                # requirement; filename evidence alone never accepts it.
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
                        routing_configuration = requirement_routing(requirement)
                        allowed_extensions = list(routing_configuration.extensions)
                        extension_allowlist_usable = routing_configuration.valid
                        validation_route = routing_configuration.route
                        extension_allowed = (
                            extension in routing_configuration.extensions
                            if routing_configuration.valid
                            else None
                        )

                        if not routing_configuration.valid:

                            decision = "needs_review"

                            reason = (
                                f"No valid extension allowlist is "
                                f"configured for {requirement.name}. "
                                "Manual review required."
                            )
                            requirement_evaluation = {
                                "error": f"No valid extension allowlist for {requirement.name}.",
                            }

                        elif not extension_allowed:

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
                        suggested_routing = requirement_routing(requirement)
                        allowed_extensions = list(suggested_routing.extensions)
                        if detected_type is None:
                            validation_route = suggested_routing.route

                if (
                    detected_type is None
                    and suggested_type is None
                    and validation_route == "unresolved"
                ):
                    applicable_routes = {
                        configuration.route
                        for item in requirements
                        if (configuration := requirement_routing(item)).valid
                        and extension in configuration.extensions
                    }
                    if applicable_routes == {"document"}:
                        validation_route = "document"

                elif not reason:

                    decision = "needs_review"

                    reason = (
                        "Unable to identify a document category "
                        "from the filename. Manual review required."
                    )
                    requirement_evaluation = {
                        "error": "No document category identified from filename.",
                    }

                # The filename resolves the target, but only the image and
                # eligible requirement names are passed to SigLIP.
                if (
                    validation_route == "visual_only"
                    and extension_allowed is True
                    and detected_type is not None
                ):
                    identified_requirement = find_requirement(requirements, detected_type)
                    if identified_requirement is not None:
                        visual_match_names = get_visual_category_names(requirements)
                        visual_validation = VisualMatchService(
                            visual_encoder=visual_encoder,
                        ).evaluate(
                            image=path,
                            eligible_requirement_names=visual_match_names,
                            target_requirement_name=identified_requirement.name,
                        )

                # Document routes retain extraction/content classification.
                # A visual-only route never enters this block.
                if (
                    validation_route == "document"
                    and (decision != "invalid" or stage1_detected_type is not None)
                ):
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
                                "error": True,
                            }
                            requirement_evaluation = {
                                "error": "Content identification failed.",
                            }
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

                if content_result.get("error"):
                    content_availability = "error"
                elif content_result.get("content_detected_type"):
                    content_availability = "available"
                elif content_validation is not None:
                    content_availability = "inconclusive"
                else:
                    content_availability = "not_run"

                if validation_route == "visual_only":
                    if (
                        visual_validation is not None
                        and visual_validation.get("visual_status") == "evaluated"
                    ):
                        visual_availability = "available"
                    elif visual_validation is not None:
                        visual_availability = "unavailable"
                    else:
                        visual_availability = "not_run"
                else:
                    visual_availability = "not_applicable"

                reconciliation = reconcile_evidence(
                    ReconciliationInput(
                        target_requirement=stage1_detected_type,
                        route=validation_route,
                        configuration_valid=extension_allowlist_usable is not False,
                        extension_allowed=extension_allowed,
                        filename=EvidenceRecord(
                            availability=(
                                "available"
                                if stage1_detected_type is not None
                                else "inconclusive"
                            ),
                            category=stage1_detected_type,
                            reason=stage1_reason,
                            details={
                                "method": validation_method,
                                "matched_alias": matched_alias,
                                "similarity": similarity,
                                "matches": matches,
                            },
                        ),
                        content=EvidenceRecord(
                            availability=content_availability,
                            category=content_result.get("content_detected_type"),
                            reason=content_result.get("reason"),
                            details=content_result,
                        ),
                        extraction_status=(
                            doc_info.get("status") if doc_info is not None else None
                        ),
                        visual=EvidenceRecord(
                            availability=visual_availability,
                            category=(
                                visual_validation.get("visual_detected_type")
                                if visual_validation
                                else None
                            ),
                            reason=(
                                visual_validation.get("reason")
                                if visual_validation
                                else None
                            ),
                            details=visual_validation,
                        ),
                        integrity_error=integrity_error,
                    )
                )
                detected_type = reconciliation.detected_type
                decision = reconciliation.decision
                reason = reconciliation.explanation

                # 8. Requirement schema diagnostics (Phase 2C is OUT OF SCOPE
                # for the validation decision).
                #
                # Requirement evaluation is NOT part of the current validation
                # workflow. A successful Phase 1 + Phase 2 result must produce
                # `matched` regardless of whether a requirement schema exists,
                # is in draft, or is disabled. Only non-blocking diagnostic
                # metadata is recorded here for the frontend.
                if (
                    validation_route == "document"
                    and doc_info is not None
                    and detected_type is not None
                    and decision != "invalid"
                ):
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
            if integrity_error is not None:
                reconciliation = reconcile_evidence(
                    ReconciliationInput(
                        target_requirement=None,
                        route="unresolved",
                        configuration_valid=True,
                        extension_allowed=None,
                        filename=EvidenceRecord("not_run"),
                        content=EvidenceRecord("not_run"),
                        extraction_status=None,
                        visual=EvidenceRecord("not_run"),
                        integrity_error=integrity_error,
                    )
                )
                detected_type = reconciliation.detected_type
                decision = reconciliation.decision
                reason = reconciliation.explanation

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
                "reconciliation": reconciliation.to_dict(),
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
                "visual_validation": visual_validation,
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
