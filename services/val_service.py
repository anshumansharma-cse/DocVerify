
import json
import logging
from pathlib import Path

from sqlmodel import Session, select

from database import engine
from models import UploadedFile, ValResult, Requirement
from services.semantic_match import match_document

logger = logging.getLogger(__name__)


def validate_uploaded_file(file_id: str, file_path: str):
    print(f"Starting validation: {file_id}")

    with Session(engine) as session:
        try:
            db_file = session.get(UploadedFile, file_id)

            if db_file is None:
                print("File record not found.")
                return

            # Stage 1: Technical precheck
            db_file.status = "processing"
            session.commit()

            path = Path(file_path)

            if not path.is_file() or path.stat().st_size == 0:
                decision = "invalid"
                detected_type = None
                confidence = 0.0
                reason = "File missing or empty."
                allowed_extensions = []
                semantic_details = {}

            else:
                # Stage 2: Semantic matching
                result = match_document(db_file.original_filename)

                detected_type = result.get("detected_type")
                confidence = result.get("best_similarity") or 0.0

                # Stage 3: Fetch checklist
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

                extension = db_file.extension.lower()

                # Stage 4: Apply checklist rules
                if requirement is None:
                    decision = "needs_review"
                    allowed_extensions = []
                    reason = "Document category could not be confidently identified or was not found in the checklist."

                else:
                    allowed_extensions = [
                        ext.lower()
                        for ext in json.loads(requirement.allowed_extensions)
                    ]

                    if extension not in allowed_extensions:
                        decision = "invalid"
                        reason = (
                            f"{extension} is not allowed for "
                            f"{requirement.name}."
                        )

                    elif result.get("decision") == "matched":
                        decision = "matched"
                        reason = "Document category and file format accepted."

                    else:
                        decision = "needs_review"
                        reason = "Semantic classification requires review."

                semantic_details = {
                    "tokens": result.get("tokens", []),
                    "matches": result.get("matches", [])
                }

            # Stage 5: Save result
            validation = ValResult(
                file_id=file_id,
                detected_type=detected_type,
                confidence=confidence,
                decision=decision,
                reasons=json.dumps({
                    "semantic_result": semantic_details,
                    "extension": db_file.extension.lower(),
                    "allowed_extensions": allowed_extensions,
                    "checklist_match": requirement.name if (
                        path.is_file() and requirement is not None
                    ) else None,
                    "reason": reason
                })
            )

            db_file.status = decision

            session.add(validation)
            session.add(db_file)
            session.commit()

            print(f"Validation completed: {db_file.status}")

        except Exception as e:
            session.rollback()
            logger.exception("Validation failed for file %s", file_id)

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
