import pytest
from pydantic import ValidationError

from services.requirement_registry import (
    REQUIREMENT_REGISTRY,
    build_schema_registry,
    get_requirement_schema,
    get_schema_lookup_status,
    list_requirement_schemas,
)
from services.requirement_schema import CategoryRequirementSchema


def _valid_schema_dict(**overrides) -> dict:
    base = {
        "category": "Marksheet",
        "schema_version": "1.0.0",
        "schema_status": "active",
        "description": "Test schema",
        "mandatory_fields": [
            {
                "field_id": "student_name",
                "label": "Student Name",
                "description": "Name of candidate",
                "aliases": ["candidate name", "name"],
                "evidence": {
                    "evidence_type": "keyword",
                    "patterns": ["name", "student"],
                },
            }
        ],
        "optional_fields": [
            {
                "field_id": "roll_number",
                "label": "Roll Number",
                "aliases": ["roll no"],
                "evidence": {
                    "evidence_type": "regex",
                    "patterns": [r"\broll\s+no\b"],
                },
            }
        ],
        "alternative_groups": [
            {
                "group_id": "score_evidence",
                "label": "Score Evidence",
                "min_required": 1,
                "options": [
                    {"field_id": "marks_obtained", "label": "Marks Obtained"},
                    {"field_id": "grade_points", "label": "Grade Points"},
                ],
            }
        ],
        "conditional_rules": [
            {
                "rule_id": "roll_requires_exam_center",
                "trigger": {"trigger_type": "field_present", "target": "roll_number"},
                "then_require_fields": [
                    {"field_id": "exam_center", "label": "Exam Center"}
                ],
            }
        ],
    }
    base.update(overrides)
    return base


def test_valid_schema_definition_succeeds():
    schema = CategoryRequirementSchema.model_validate(_valid_schema_dict())

    assert schema.category == "Marksheet"
    assert schema.is_evaluation_eligible is True
    assert len(schema.mandatory_fields) == 1
    assert len(schema.alternative_groups) == 1
    assert len(schema.conditional_rules) == 1


def test_duplicate_field_ids_rejected():
    data = _valid_schema_dict(
        optional_fields=[{"field_id": "student_name", "label": "Duplicate Name"}]
    )

    with pytest.raises(ValidationError, match="Duplicate field_id"):
        CategoryRequirementSchema.model_validate(data)


def test_invalid_regex_pattern_in_evidence_rejected():
    data = _valid_schema_dict(
        mandatory_fields=[
            {
                "field_id": "bad_regex",
                "label": "Bad Regex",
                "evidence": {
                    "evidence_type": "regex",
                    "patterns": ["[unclosed"],
                },
            }
        ]
    )

    with pytest.raises(ValidationError, match="Invalid regex pattern"):
        CategoryRequirementSchema.model_validate(data)


def test_invalid_regex_in_keyword_trigger_rejected():
    data = _valid_schema_dict(
        conditional_rules=[
            {
                "rule_id": "bad_trigger",
                "trigger": {"trigger_type": "keyword_present", "target": "(unclosed"},
                "then_require_fields": [{"field_id": "extra", "label": "Extra"}],
            }
        ]
    )

    with pytest.raises(ValidationError, match="Invalid regex"):
        CategoryRequirementSchema.model_validate(data)


def test_alternative_group_min_required_exceeding_options_rejected():
    data = _valid_schema_dict(
        alternative_groups=[
            {
                "group_id": "too_strict",
                "label": "Too Strict",
                "min_required": 3,
                "options": [
                    {"field_id": "opt_1", "label": "Option 1"},
                    {"field_id": "opt_2", "label": "Option 2"},
                ],
            }
        ]
    )

    with pytest.raises(ValidationError, match="min_required"):
        CategoryRequirementSchema.model_validate(data)


def test_conditional_rule_unknown_field_present_rejected():
    data = _valid_schema_dict(
        conditional_rules=[
            {
                "rule_id": "missing_target",
                "trigger": {"trigger_type": "field_present", "target": "nonexistent"},
                "then_require_fields": [{"field_id": "extra", "label": "Extra"}],
            }
        ]
    )

    with pytest.raises(ValidationError, match="unknown field_id"):
        CategoryRequirementSchema.model_validate(data)


def test_conditional_rule_extension_in_validates():
    data = _valid_schema_dict(
        conditional_rules=[
            {
                "rule_id": "pdf_only_rule",
                "trigger": {"trigger_type": "extension_in", "target": [".PDF", ".docx"]},
                "then_require_fields": [{"field_id": "digital_seal", "label": "Seal"}],
            }
        ]
    )
    schema = CategoryRequirementSchema.model_validate(data)
    assert schema.conditional_rules[0].trigger.target == [".pdf", ".docx"]


def test_registry_contains_only_draft_illustrative_schemas():
    assert len(REQUIREMENT_REGISTRY) >= 2
    for schema in list_requirement_schemas():
        assert schema.schema_status == "draft"
        assert schema.is_evaluation_eligible is False


def test_case_insensitive_lookup_preserves_canonical_category():
    schema = get_requirement_schema("  rEsUmE  ")
    assert schema is not None
    assert schema.category == "Resume"

    noc_schema = get_requirement_schema("noc")
    assert noc_schema is not None
    assert noc_schema.category == "NOC"


def test_draft_and_disabled_schemas_not_eligible_when_active_only():
    custom_registry = build_schema_registry(
        [
            _valid_schema_dict(category="Resume", schema_status="draft"),
            _valid_schema_dict(category="NOC", schema_status="disabled"),
            _valid_schema_dict(category="Marksheet", schema_status="active"),
        ]
    )

    assert get_requirement_schema("Resume", active_only=True, registry=custom_registry) is None
    assert get_requirement_schema("NOC", active_only=True, registry=custom_registry) is None
    active = get_requirement_schema("marksheet", active_only=True, registry=custom_registry)
    assert active is not None
    assert active.category == "Marksheet"

    draft_status = get_schema_lookup_status("Resume", registry=custom_registry)
    assert draft_status["found"] is True
    assert draft_status["eligible_for_evaluation"] is False
    assert draft_status["schema_status"] == "draft"

    disabled_status = get_schema_lookup_status("NOC", registry=custom_registry)
    assert disabled_status["found"] is True
    assert disabled_status["eligible_for_evaluation"] is False
    assert disabled_status["schema_status"] == "disabled"


def test_unknown_category_lookup_returns_none_and_not_found():
    assert get_requirement_schema("Medical Certificate") is None
    status = get_schema_lookup_status("Medical Certificate")
    assert status["found"] is False
    assert status["eligible_for_evaluation"] is False
    assert status["schema_status"] is None


def test_field_spec_supports_evidence_specs_with_all_and_any():
    data = _valid_schema_dict(
        mandatory_fields=[
            {
                "field_id": "dob",
                "label": "Date of Birth",
                "evidence_combination": "all",
                "evidence_specs": [
                    {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                    {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"]},
                ],
            },
            {
                "field_id": "contact",
                "label": "Contact",
                "evidence_combination": "any",
                "evidence_specs": [
                    {"evidence_type": "keyword", "patterns": ["email"]},
                    {"evidence_type": "keyword", "patterns": ["phone"]},
                ],
            },
        ]
    )
    schema = CategoryRequirementSchema.model_validate(data)
    assert len(schema.mandatory_fields[0].resolved_evidence_specs()) == 2
    assert schema.mandatory_fields[0].evidence_combination == "all"
    assert schema.mandatory_fields[1].evidence_combination == "any"


def test_field_spec_rejects_both_evidence_and_evidence_specs():
    data = _valid_schema_dict(
        mandatory_fields=[
            {
                "field_id": "conflict",
                "label": "Conflict",
                "evidence": {"evidence_type": "keyword", "patterns": ["foo"]},
                "evidence_specs": [{"evidence_type": "keyword", "patterns": ["bar"]}],
            }
        ]
    )

    with pytest.raises(ValidationError, match="cannot specify both"):
        CategoryRequirementSchema.model_validate(data)


def test_conditional_rule_rejects_self_or_chained_conditional_target():
    self_ref = _valid_schema_dict(
        conditional_rules=[
            {
                "rule_id": "self_ref",
                "trigger": {"trigger_type": "field_present", "target": "cond_field"},
                "then_require_fields": [
                    {"field_id": "cond_field", "label": "Conditional Field"}
                ],
            }
        ]
    )
    with pytest.raises(ValidationError, match="independently evaluated fields"):
        CategoryRequirementSchema.model_validate(self_ref)

    chained = _valid_schema_dict(
        conditional_rules=[
            {
                "rule_id": "rule_1",
                "trigger": {"trigger_type": "field_present", "target": "roll_number"},
                "then_require_fields": [
                    {"field_id": "cond_a", "label": "Cond A"}
                ],
            },
            {
                "rule_id": "rule_2",
                "trigger": {"trigger_type": "field_present", "target": "cond_a"},
                "then_require_fields": [
                    {"field_id": "cond_b", "label": "Cond B"}
                ],
            },
        ]
    )
    with pytest.raises(ValidationError, match="independently evaluated fields"):
        CategoryRequirementSchema.model_validate(chained)
