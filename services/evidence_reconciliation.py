"""Pure final-decision policy for document and visual validation evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal


EvidenceAvailability = Literal[
    "available",
    "inconclusive",
    "not_applicable",
    "not_run",
    "unavailable",
    "error",
]
ValidationRoute = Literal["document", "visual_only", "unresolved"]

# These provisional guards are informed by the inspected final_test sample,
# not calibrated probabilities. Bottle uses a narrower target margin only;
# its 0.05 score floor remains. Other target categories retain 0.07.
# Contradictions keep their independent 0.05 score and margin guards.
VISUAL_MINIMUM_MARGIN = 0.07
VISUAL_MINIMUM_SIMILARITY = 0.05
VISUAL_BOTTLE_MINIMUM_MARGIN = 0.02
VISUAL_CONTRADICTION_MINIMUM_MARGIN = 0.05


@dataclass(frozen=True)
class EvidenceRecord:
    availability: EvidenceAvailability
    category: str | None = None
    reason: str | None = None
    details: dict[str, Any] | None = None


@dataclass(frozen=True)
class ReconciliationInput:
    target_requirement: str | None
    route: ValidationRoute
    configuration_valid: bool
    extension_allowed: bool | None
    filename: EvidenceRecord
    content: EvidenceRecord
    extraction_status: str | None
    visual: EvidenceRecord
    integrity_error: str | None = None


@dataclass(frozen=True)
class ReconciliationResult:
    decision: str
    detected_type: str | None
    reason_code: str
    explanation: str

    def to_dict(self) -> dict[str, str | None]:
        return {
            "decision": self.decision,
            "detected_type": self.detected_type,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
        }


def _result(
    decision: str,
    detected_type: str | None,
    reason_code: str,
    explanation: str,
) -> ReconciliationResult:
    return ReconciliationResult(decision, detected_type, reason_code, explanation)


def _visual_outcome(
    visual: EvidenceRecord,
    target: str,
) -> tuple[str | None, float | None, float | None, str | None]:
    """Return top category, top score, top-two margin, and an input error."""
    if not isinstance(visual.details, dict):
        return None, None, None, "visual evidence details are malformed"
    matches = visual.details.get("visual_matches")
    if not isinstance(matches, list) or len(matches) < 2:
        return None, None, None, "fewer than two eligible visual candidates"

    candidates: list[tuple[str, float]] = []
    for match in matches:
        if not isinstance(match, dict):
            return None, None, None, "visual candidate is not an object"
        name, score = match.get("requirement_name"), match.get("similarity")
        if not isinstance(name, str) or not name.strip():
            return None, None, None, "visual candidate has an invalid requirement name"
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            return None, None, None, "visual candidate has an invalid similarity score"
        try:
            score = float(score)
        except (OverflowError, TypeError, ValueError):
            return None, None, None, "visual candidate has an invalid similarity score"
        if not math.isfinite(score):
            return None, None, None, "visual candidate has a non-finite similarity score"
        candidates.append((name.strip(), score))

    candidates.sort(key=lambda item: item[1], reverse=True)
    if len(candidates) < 2:
        return None, None, None, "fewer than two valid visual candidates"
    names = [name.casefold() for name, _ in candidates]
    if len(set(names)) != len(names):
        return None, None, None, "visual candidates contain duplicate categories"
    if not any(name.casefold() == target.casefold() for name, _ in candidates):
        return None, None, None, "target requirement is absent from visual candidates"
    if candidates[0][1] == candidates[1][1]:
        return None, None, None, "visual candidates are not uniquely ranked"

    return (
        candidates[0][0],
        candidates[0][1],
        candidates[0][1] - candidates[1][1],
        None,
    )


def reconcile_evidence(evidence: ReconciliationInput) -> ReconciliationResult:
    """Reconcile precomputed evidence without performing I/O or inference."""
    target = evidence.target_requirement

    if evidence.integrity_error is not None:
        return _result(
            "invalid",
            None,
            "upload_integrity_failure",
            evidence.integrity_error,
        )

    if not evidence.configuration_valid:
        return _result(
            "needs_review",
            None,
            "invalid_requirement_configuration",
            (
                f"No valid extension allowlist is configured for {target}. "
                "Manual review required."
            ),
        )

    if target is None:
        return _result(
            "needs_review",
            None,
            "target_unresolved",
            "Filename did not establish a unique target requirement; manual review is required.",
        )

    if evidence.extension_allowed is not True:
        if evidence.route == "visual_only":
            return _result(
                "invalid",
                target,
                "visual_extension_disallowed",
                f"The uploaded extension is not allowed for visual-only requirement {target}; visual inference was not run.",
            )
        if evidence.content.availability == "available":
            if evidence.content.category == target:
                return _result(
                    "needs_review",
                    target,
                    "correct_content_disallowed_extension",
                    f"Content supports {target}, but the uploaded extension is disallowed; manual review is required.",
                )
            if evidence.content.category is not None:
                return _result(
                    "invalid",
                    None,
                    "wrong_content_disallowed_extension",
                    f"Content identifies {evidence.content.category}, not {target}, and the uploaded extension is disallowed.",
                )
        return _result(
            "invalid",
            target,
            "document_extension_disallowed",
            f"The uploaded extension is not allowed for {target}.",
        )

    if evidence.route == "visual_only":
        if evidence.visual.availability != "available":
            return _result(
                "needs_review",
                None,
                "visual_evidence_unavailable",
                evidence.visual.reason
                or "Visual evidence is unavailable or inconclusive; manual review is required.",
            )
        top_category, top_similarity, margin, error = _visual_outcome(
            evidence.visual,
            target,
        )
        if (
            error
            or top_category is None
            or top_similarity is None
            or margin is None
        ):
            return _result(
                "needs_review",
                None,
                "visual_evidence_insufficient",
                error or "Visual evidence is insufficient to identify an object.",
            )
        if top_category.casefold() == target.casefold():
            minimum_margin = (
                VISUAL_BOTTLE_MINIMUM_MARGIN
                if target.casefold() == "bottle"
                else VISUAL_MINIMUM_MARGIN
            )
            if margin < minimum_margin:
                return _result(
                    "needs_review",
                    None,
                    "visual_ranking_ambiguous",
                    (
                        f"Visual top-two cosine margin {margin:.6f} is below the "
                        f"provisional {minimum_margin:.2f} target-acceptance "
                        "boundary."
                    ),
                )
            if top_similarity < VISUAL_MINIMUM_SIMILARITY:
                return _result(
                    "needs_review",
                    None,
                    "visual_similarity_weak",
                    (
                        f"Visual top-category cosine {top_similarity:.6f} is below "
                        f"the provisional {VISUAL_MINIMUM_SIMILARITY:.2f} "
                        "minimum-score guard; manual review is required."
                    ),
                )
            return _result(
                "matched",
                target,
                "visual_target_ranked_with_separation",
                (
                    f"SigLIP ranked {target} first with a top-two cosine "
                    f"margin of {margin:.6f}; this provisional ranking rule "
                    "and the minimum-score guard are not calibrated probabilities."
                ),
            )
        if (
            top_similarity < VISUAL_MINIMUM_SIMILARITY
            or margin < VISUAL_CONTRADICTION_MINIMUM_MARGIN
        ):
            return _result(
                "needs_review",
                None,
                "visual_contradiction_insufficient",
                (
                    f"Visual winner {top_category} scored {top_similarity:.6f} "
                    f"with a top-two margin of {margin:.6f}; contradiction review "
                    "requires both a provisional minimum cosine of "
                    f"{VISUAL_MINIMUM_SIMILARITY:.2f} and margin of at least "
                    f"{VISUAL_CONTRADICTION_MINIMUM_MARGIN:.2f}. These guards are "
                    "dataset-informed but not calibrated."
                ),
            )
        return _result(
            "invalid",
            top_category,
            "different_visual_object_ranked_with_reliability_guards",
            (
                f"SigLIP uniquely ranked {top_category} above target {target} "
                f"(top cosine {top_similarity:.6f}, top-two margin {margin:.6f}); "
                "the provisional dataset-informed contradiction guards passed. "
                "They are not calibrated, and review may still be appropriate "
                "for out-of-scope images."
            ),
        )

    if evidence.route != "document":
        return _result(
            "needs_review",
            None,
            "validation_route_unresolved",
            "The requirement allowlist does not establish a safe validation route.",
        )

    if evidence.extraction_status == "extraction_failed":
        return _result(
            "processing_failed",
            None,
            "document_extraction_failed",
            "Document extraction failed unexpectedly.",
        )

    if (
        evidence.filename.availability == "available"
        and evidence.filename.category
        and evidence.filename.category.casefold() == target.casefold()
        and evidence.content.availability == "available"
        and evidence.content.category
        and evidence.content.category.casefold() == target.casefold()
        and evidence.extraction_status == "ok"
    ):
        return _result(
            "matched",
            target,
            "document_filename_and_content_agree",
            f"Filename and readable document content both identify {target}, and the extension is allowed.",
        )

    if (
        evidence.content.availability == "available"
        and evidence.content.category
        and evidence.content.category.casefold() != target.casefold()
    ):
        if evidence.extension_allowed is False:
            return _result(
                "invalid",
                None,
                "wrong_content_disallowed_extension",
                f"Content identifies {evidence.content.category}, not {target}, and the uploaded extension is disallowed.",
            )
        return _result(
            "needs_review",
            None,
            "document_filename_content_conflict",
            f"Filename identifies {target}, but content identifies {evidence.content.category}; manual review is required.",
        )

    if evidence.content.availability == "available" and evidence.content.category:
        if (
            evidence.filename.availability == "available"
            and evidence.filename.category
            and evidence.filename.category.casefold() == target.casefold()
            and evidence.extraction_status != "ok"
        ):
            return _result(
                "needs_review",
                None,
                "document_extraction_inconclusive",
                (
                    evidence.content.reason
                    or f"Extraction status is {evidence.extraction_status}; manual review is required."
                ),
            )
        return _result(
            "needs_review",
            None,
            "content_only_identification",
            f"Content identifies {target}, but independent filename evidence did not confirm the target.",
        )

    if evidence.extraction_status not in {None, "ok"}:
        return _result(
            "needs_review",
            None,
            "document_extraction_inconclusive",
            evidence.content.reason
            or f"Document extraction status is {evidence.extraction_status}; manual review is required.",
        )

    return _result(
        "needs_review",
        None,
        "document_content_inconclusive",
        evidence.content.reason
        or f"Content evidence did not confirm {target}; manual review is required.",
    )
