import json

import pytest

from models import Requirement
from services.evidence_reconciliation import (
    EvidenceRecord,
    ReconciliationInput,
    VISUAL_BOTTLE_MINIMUM_MARGIN,
    VISUAL_CONTRADICTION_MINIMUM_MARGIN,
    VISUAL_MINIMUM_MARGIN,
    VISUAL_MINIMUM_SIMILARITY,
    reconcile_evidence,
)
from services.requirement_routing import (
    globally_allowed_extensions,
    requirement_routing,
)


@pytest.mark.parametrize(
    ("extensions", "route"),
    [
        (["PDF", " DOCX "], "document"),
        (["jpg"], "visual_only"),
        (["JPG", " jpeg ", "PNG"], "visual_only"),
        (["pdf", "jpg"], "document"),
        (["png", "jpeg"], "visual_only"),
        (["pdf", "png"], "document"),
    ],
)
def test_database_allowlists_select_a_consistent_route(extensions, route):
    requirement = Requirement(
        name="Configured category",
        allowed_extensions=json.dumps(extensions),
    )
    configuration = requirement_routing(requirement)
    assert configuration.valid is True
    assert configuration.route == route
    assert all(extension.startswith(".") for extension in configuration.extensions)


@pytest.mark.parametrize(
    "raw",
    ["", "{bad", "{}", "[]", "[null]", '[".pdf", null]', '[".gif"]', '["/tmp/file.pdf"]'],
)
def test_invalid_or_unsupported_allowlists_have_no_route(raw):
    configuration = requirement_routing(
        Requirement(name="Broken", allowed_extensions=raw)
    )
    assert configuration.valid is False
    assert configuration.route == "unresolved"
    assert configuration.extensions == ()


def test_global_upload_union_uses_validated_allowlists_only():
    requirements = [
        Requirement(name="Document", allowed_extensions='[".pdf", ".jpg"]'),
        Requirement(name="Visual", allowed_extensions='[".png"]'),
        Requirement(name="Malformed", allowed_extensions='[".docx", null]'),
        Requirement(name="Unsupported", allowed_extensions='[".gif"]'),
    ]
    assert globally_allowed_extensions(requirements) == {".pdf", ".jpg", ".png"}


def _document_input(*, allowed, content, status="ok", config=True):
    return ReconciliationInput(
        target_requirement="NOC",
        route="document",
        configuration_valid=config,
        extension_allowed=allowed,
        filename=EvidenceRecord("available", "NOC"),
        content=content,
        extraction_status=status,
        visual=EvidenceRecord("not_applicable"),
    )


@pytest.mark.parametrize(
    ("allowed", "content_category", "expected"),
    [
        (True, "NOC", "matched"),
        (True, "Resume", "needs_review"),
        (False, "NOC", "needs_review"),
        (False, "Resume", "invalid"),
    ],
)
def test_document_extension_content_decision_matrix(
    allowed,
    content_category,
    expected,
):
    result = reconcile_evidence(
        _document_input(
            allowed=allowed,
            content=EvidenceRecord("available", content_category),
        )
    )
    assert result.decision == expected


def test_malformed_configuration_never_matches_even_with_agreeing_evidence():
    result = reconcile_evidence(
        _document_input(
            allowed=True,
            content=EvidenceRecord("available", "NOC"),
            config=False,
        )
    )
    assert result.decision == "needs_review"
    assert result.reason_code == "invalid_requirement_configuration"


@pytest.mark.parametrize(
    ("filename", "content", "status", "expected"),
    [
        (EvidenceRecord("available", "NOC"), EvidenceRecord("not_run"), "ok", "needs_review"),
        (EvidenceRecord("inconclusive"), EvidenceRecord("available", "NOC"), "ok", "needs_review"),
        (EvidenceRecord("available", "NOC"), EvidenceRecord("inconclusive"), "ok", "needs_review"),
        (EvidenceRecord("available", "NOC"), EvidenceRecord("available", "NOC"), "ocr_unavailable", "needs_review"),
        (EvidenceRecord("available", "NOC"), EvidenceRecord("available", "NOC"), "extraction_failed", "processing_failed"),
    ],
)
def test_document_evidence_availability_controls_acceptance(
    filename,
    content,
    status,
    expected,
):
    result = reconcile_evidence(
        ReconciliationInput(
            target_requirement="NOC",
            route="document",
            configuration_valid=True,
            extension_allowed=True,
            filename=filename,
            content=content,
            extraction_status=status,
            visual=EvidenceRecord("not_applicable"),
        )
    )
    assert result.decision == expected


def _visual_input(
    matches,
    *,
    target="Bottle",
    availability="available",
    reason=None,
    allowed=True,
):
    return ReconciliationInput(
        target_requirement=target,
        route="visual_only",
        configuration_valid=True,
        extension_allowed=allowed,
        filename=EvidenceRecord("available", target),
        content=EvidenceRecord("not_applicable"),
        extraction_status=None,
        visual=EvidenceRecord(
            availability,
            reason=reason,
            details={"visual_matches": matches},
        ),
    )


@pytest.mark.parametrize(
    ("matches", "expected", "detected"),
    [
        (
            [
                {"requirement_name": "Bottle", "similarity": 0.20},
                {"requirement_name": "Monitor", "similarity": 0.10},
            ],
            "matched",
            "Bottle",
        ),
        (
            [
                {"requirement_name": "Monitor", "similarity": 0.20},
                {"requirement_name": "Bottle", "similarity": 0.10},
            ],
            "invalid",
            "Monitor",
        ),
        (
            [
                {"requirement_name": "Bottle", "similarity": 0.20},
                {
                    "requirement_name": "Monitor",
                    "similarity": 0.20 - VISUAL_BOTTLE_MINIMUM_MARGIN / 2,
                },
            ],
            "needs_review",
            None,
        ),
    ],
)
def test_visual_ranking_requires_a_clear_margin(matches, expected, detected):
    result = reconcile_evidence(_visual_input(matches))
    assert result.decision == expected
    assert result.detected_type == detected


def test_visual_target_and_competitor_tie_requires_review():
    result = reconcile_evidence(
        _visual_input(
            [
                {"requirement_name": "Bottle", "similarity": 0.20},
                {"requirement_name": "Monitor", "similarity": 0.20},
            ]
        )
    )
    assert result.decision == "needs_review"
    assert result.reason_code == "visual_evidence_insufficient"


@pytest.mark.parametrize(
    ("matches", "expected", "reason_code"),
    [
        (
            [
                {"requirement_name": "Monitor", "similarity": 0.040001},
                {"requirement_name": "Bottle", "similarity": 0.040000},
            ],
            "needs_review",
            "visual_contradiction_insufficient",
        ),
        (
            [
                {"requirement_name": "Monitor", "similarity": 0.0501},
                {"requirement_name": "Bottle", "similarity": 0.0500},
            ],
            "needs_review",
            "visual_contradiction_insufficient",
        ),
        (
            [
                {"requirement_name": "Monitor", "similarity": 0.04},
                {"requirement_name": "Bottle", "similarity": -0.02},
            ],
            "needs_review",
            "visual_contradiction_insufficient",
        ),
        (
            [
                {"requirement_name": "Monitor", "similarity": 0.10},
                {
                    "requirement_name": "Bottle",
                    "similarity": 0.10 - VISUAL_CONTRADICTION_MINIMUM_MARGIN,
                },
            ],
            "invalid",
            "different_visual_object_ranked_with_reliability_guards",
        ),
        (
            [
                {"requirement_name": "Monitor", "similarity": VISUAL_MINIMUM_SIMILARITY},
                {"requirement_name": "Bottle", "similarity": 0.0},
            ],
            "invalid",
            "different_visual_object_ranked_with_reliability_guards",
        ),
    ],
)
def test_visual_contradiction_requires_provisional_score_and_margin_guards(
    matches,
    expected,
    reason_code,
):
    result = reconcile_evidence(_visual_input(matches))
    assert result.decision == expected
    assert result.reason_code == reason_code


@pytest.mark.parametrize(
    ("target_score", "competitor_score", "expected", "reason_code"),
    [
        (0.20, 0.130001, "needs_review", "visual_ranking_ambiguous"),
        (0.20, 0.13, "matched", "visual_target_ranked_with_separation"),
        (
            VISUAL_MINIMUM_SIMILARITY,
            VISUAL_MINIMUM_SIMILARITY - VISUAL_MINIMUM_MARGIN,
            "matched",
            "visual_target_ranked_with_separation",
        ),
        (
            VISUAL_MINIMUM_SIMILARITY - 0.000001,
            -0.03,
            "needs_review",
            "visual_similarity_weak",
        ),
    ],
)
def test_visual_target_acceptance_keeps_margin_guard_and_rejects_weak_scores(
    target_score,
    competitor_score,
    expected,
    reason_code,
):
    result = reconcile_evidence(
        _visual_input(
            [
                {"requirement_name": "Monitor", "similarity": target_score},
                {"requirement_name": "Bottle", "similarity": competitor_score},
            ],
            target="Monitor",
        )
    )
    assert result.decision == expected
    assert result.reason_code == reason_code


@pytest.mark.parametrize(
    ("target_score", "competitor_score", "expected", "reason_code"),
    [
        (
            0.10,
            0.10 - VISUAL_BOTTLE_MINIMUM_MARGIN,
            "matched",
            "visual_target_ranked_with_separation",
        ),
        (
            0.10,
            0.10 - VISUAL_BOTTLE_MINIMUM_MARGIN + 0.000001,
            "needs_review",
            "visual_ranking_ambiguous",
        ),
    ],
)
def test_bottle_target_uses_provisional_category_margin(
    target_score,
    competitor_score,
    expected,
    reason_code,
):
    result = reconcile_evidence(
        _visual_input(
            [
                {"requirement_name": "Bottle", "similarity": target_score},
                {"requirement_name": "Monitor", "similarity": competitor_score},
            ]
        )
    )
    assert result.decision == expected
    assert result.reason_code == reason_code


def test_bottle_target_retains_minimum_similarity_guard():
    result = reconcile_evidence(
        _visual_input(
            [
                {"requirement_name": "Bottle", "similarity": 0.048461989},
                {"requirement_name": "Monitor", "similarity": 0.025471233},
            ]
        )
    )
    assert result.decision == "needs_review"
    assert result.reason_code == "visual_similarity_weak"


@pytest.mark.parametrize(
    ("availability", "matches"),
    [
        ("unavailable", [{"requirement_name": "Bottle", "similarity": 0.2}]),
        ("available", [{"requirement_name": "Bottle", "similarity": 0.2}]),
        ("available", []),
        (
            "available",
            [
                {"requirement_name": "Bottle", "similarity": 0.2},
                {"requirement_name": "Monitor", "similarity": "0.1"},
            ],
        ),
        (
            "available",
            [
                {"requirement_name": "Bottle", "similarity": 0.2},
                None,
            ],
        ),
        (
            "available",
            [
                {"requirement_name": "Bottle", "similarity": 0.2},
                {"requirement_name": " bottle ", "similarity": 0.1},
            ],
        ),
    ],
)
def test_visual_unavailable_or_insufficient_evidence_requires_review(
    availability,
    matches,
):
    result = reconcile_evidence(
        _visual_input(
            matches,
            availability=availability,
            reason="Model or cache unavailable.",
        )
    )
    assert result.decision == "needs_review"


def test_disallowed_visual_extension_does_not_infer():
    result = reconcile_evidence(
        _visual_input(
            [
                {"requirement_name": "Bottle", "similarity": 0.5},
                {"requirement_name": "Monitor", "similarity": 0.1},
            ],
            allowed=False,
        )
    )
    assert result.decision == "invalid"
    assert result.reason_code == "visual_extension_disallowed"
