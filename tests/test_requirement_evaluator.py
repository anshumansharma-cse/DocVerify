"""
Comprehensive tests for Phase 2C Requirement Evaluation Engine.
"""

import pytest
from pydantic import ValidationError

from services.requirement_evaluator import (
    RequirementEvaluator,
    evaluate_requirements,
    _redact_snippet,
    _truncate_snippet,
    _clean_snippet,
    _get_lines_with_offsets,
)
from services.requirement_schema import (
    CategoryRequirementSchema,
    EvidenceSpec,
    EvidenceType,
    ExtractionExpectation,
    FieldSpec,
    AlternativeGroup,
    ConditionalRule,
    ConditionalTrigger,
)


def _valid_active_schema(**overrides) -> CategoryRequirementSchema:
    """Create a valid active schema for testing (no default fields injected)."""
    base = {
        "category": "TestCategory",
        "schema_version": "1.0.0",
        "schema_status": "active",
        "description": "Test schema",
        "mandatory_fields": [],
        "optional_fields": [],
        "alternative_groups": [],
        "conditional_rules": [],
    }
    base.update(overrides)
    return CategoryRequirementSchema.model_validate(base)


def _schema_with_field(field_spec: dict, **overrides) -> CategoryRequirementSchema:
    """Create a schema with a specific mandatory field."""
    base = {
        "category": "TestCategory",
        "schema_version": "1.0.0",
        "schema_status": "active",
        "description": "Test schema",
        "mandatory_fields": [field_spec],
        "optional_fields": [],
        "alternative_groups": [],
        "conditional_rules": [],
    }
    base.update(overrides)
    return CategoryRequirementSchema.model_validate(base)


class TestPrivacyUtilities:
    """Tests for privacy-safe snippet handling."""

    def test_redact_email_local_part(self):
        text = "Contact: john.doe@example.com for more info"
        result = _redact_snippet(text)
        assert "[REDACTED]@example.com" in result
        assert "john.doe" not in result

    def test_redact_long_digit_sequences(self):
        text = "Account number: 1234567890 and phone 5551234"
        result = _redact_snippet(text)
        assert "[REDACTED]" in result
        assert "1234567890" not in result
        assert "5551234" not in result  # 7 digits - should be redacted

    def test_redact_six_or_more_digits(self):
        text = "ID: 123456 and code 12345"
        result = _redact_snippet(text)
        assert "[REDACTED]" in result
        assert "123456" not in result
        assert "12345" in result  # 5 digits - should NOT be redacted

    @pytest.mark.parametrize(
        "phone_number",
        [
            "415 555 2671",
            "415-555-2671",
            "+1 (415) 555-2671",
            "+91 98765 43210",
        ],
    )
    def test_redact_formatted_phone_numbers(self, phone_number):
        result = _redact_snippet(f"Call {phone_number}")

        assert "[REDACTED]" in result
        assert phone_number not in result

    @pytest.mark.parametrize(
        "text",
        [
            "Room 101, floor 2; code 12-34",
            "Date 2024-12-15; amount 42",
            "Date 15-12-2024; count 3",
        ],
    )
    def test_formatted_short_numbers_dates_and_values_are_not_redacted(self, text):

        assert _redact_snippet(text) == text

    def test_truncate_snippet_short(self):
        text = "Short text"
        result = _truncate_snippet(text, max_len=20)
        assert result == "Short text"

    def test_truncate_snippet_long(self):
        text = "This is a very long text that should be truncated"
        result = _truncate_snippet(text, max_len=20)
        assert len(result) <= 20
        assert result.endswith("...")

    def test_clean_snippet_combines_both(self):
        text = "  Email: john.doe@example.com  ID: 1234567890  "
        result = _clean_snippet(text)
        assert "[REDACTED]@example.com" in result
        assert "[REDACTED]" in result
        assert "john.doe" not in result
        assert "1234567890" not in result


class TestBasicFieldEvaluation:
    """Tests for basic field evaluation."""

    def test_mandatory_field_satisfied(self):
        schema = _schema_with_field({
            "field_id": "name",
            "label": "Full Name",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["john doe"],
            },
        })
        text = "Name: John Doe"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "name")
        assert field_eval.outcome == "satisfied"
        assert field_eval.evidence_type == "keyword"
        assert len(field_eval.evidence_snippets) > 0

    def test_mandatory_field_missing(self):
        schema = _schema_with_field({
            "field_id": "name",
            "label": "Full Name",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["john doe"],
            },
        })
        text = "Name: Jane Smith"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "name")
        assert field_eval.outcome == "missing"

    def test_optional_field_missing_does_not_block(self):
        schema = _schema_with_field({
            "field_id": "name",
            "label": "Full Name",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["john doe"],
            },
        })
        schema.optional_fields = [
            FieldSpec(
                field_id="optional_field",
                label="Optional Field",
                evidence=EvidenceSpec(
                    evidence_type="keyword",
                    patterns=["missing_pattern"],
                ),
            )
        ]
        text = "Name: John Doe"
        result = evaluate_requirements(schema, text)

        # Mandatory satisfied
        mandatory = next(f for f in result.field_evaluations if f.field_id == "name")
        assert mandatory.outcome == "satisfied"

        # Optional missing
        optional = next(f for f in result.field_evaluations if f.field_id == "optional_field")
        assert optional.outcome == "missing"

        # Overall should still be matched (optional doesn't block)
        assert result.overall_decision == "matched"

    def test_no_evidence_configured_returns_uncertain(self):
        schema = _schema_with_field({
            "field_id": "no_evidence",
            "label": "No Evidence Field",
            # No evidence or evidence_specs
        })
        text = "Some text"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "no_evidence")
        assert field_eval.outcome == "uncertain"
        assert "No evidence specification configured" in field_eval.reason


class TestEvidenceCombination:
    """Tests for evidence_combination logic (all/any)."""

    def test_all_combination_succeeds(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"], "extraction_expectation": {"treat_ambiguous_as_uncertain": False}},
            ],
        })
        text = "Date of Birth: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "satisfied"

    def test_all_combination_fails_when_one_missing(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"]},
            ],
        })
        text = "Date of Birth:"  # No date
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "missing"

    def test_all_combination_uncertain_when_ambiguous(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {
                    "evidence_type": "date",
                    "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                    "extraction_expectation": {"treat_ambiguous_as_uncertain": True},
                },
            ],
        })
        text = "Date of Birth: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        # Date is ambiguous -> uncertain
        assert field_eval.outcome == "uncertain"

    def test_any_combination_succeeds_when_one_matches(self):
        schema = _schema_with_field({
            "field_id": "contact",
            "label": "Contact",
            "evidence_combination": "any",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["email"]},
                {"evidence_type": "keyword", "patterns": ["phone"]},
            ],
        })
        text = "Email: test@example.com"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "contact")
        assert field_eval.outcome == "satisfied"

    def test_any_combination_uncertain_when_none_satisfied_but_one_uncertain(self):
        # Note: keyword matches don't currently use treat_ambiguous_as_uncertain,
        # so this test uses a date spec to create uncertainty
        schema = _schema_with_field({
            "field_id": "contact",
            "label": "Contact",
            "evidence_combination": "any",
            "evidence_specs": [
                {
                    "evidence_type": "date",
                    "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                    "extraction_expectation": {"treat_ambiguous_as_uncertain": True},
                },
                {"evidence_type": "keyword", "patterns": ["phone"]},
            ],
        })
        text = "Date: 15/06/1990"  # Date found but ambiguous
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "contact")
        assert field_eval.outcome == "uncertain"

    def test_any_combination_missing_when_all_missing(self):
        schema = _schema_with_field({
            "field_id": "contact",
            "label": "Contact",
            "evidence_combination": "any",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["email"]},
                {"evidence_type": "keyword", "patterns": ["phone"]},
            ],
        })
        text = "Address: 123 Main St"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "contact")
        assert field_eval.outcome == "missing"

    def test_both_legacy_evidence_and_evidence_specs_raises_error(self):
        with pytest.raises(ValidationError, match="cannot specify both"):
            _schema_with_field({
                "field_id": "conflict",
                "label": "Conflict",
                "evidence": {"evidence_type": "keyword", "patterns": ["foo"]},
                "evidence_specs": [{"evidence_type": "keyword", "patterns": ["bar"]}],
            })


class TestEvidenceAssociation:
    """Tests for evidence association (local context for 'all' combination)."""

    def test_label_and_value_same_line(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"], "extraction_expectation": {"treat_ambiguous_as_uncertain": False}},
            ],
        })
        text = "Date of Birth: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "satisfied"

    def test_label_and_value_next_non_empty_line(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"], "extraction_expectation": {"treat_ambiguous_as_uncertain": False}},
            ],
        })
        text = "Date of Birth:\n15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "satisfied"

    @pytest.mark.parametrize("separator", ["\r\n", "\x85", "\u2028", "\u2029"])
    def test_anchor_association_and_offsets_with_line_separators(self, separator):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["Date of Birth"]},
                {
                    "evidence_type": "date",
                    "patterns": [r"\b15/06/1990\b"],
                    "extraction_expectation": {
                        "treat_ambiguous_as_uncertain": False
                    },
                },
            ],
        })
        text = f"Date of Birth:{separator}15/06/1990"

        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        date_start = len("Date of Birth:") + len(separator)
        assert field_eval.outcome == "satisfied"
        assert field_eval.match_locations == [
            {"line_idx": 0, "char_start": 0, "char_end": len("Date of Birth")},
            {
                "line_idx": 1,
                "char_start": date_start,
                "char_end": date_start + len("15/06/1990"),
            },
        ]

    def test_unrelated_labelled_line_must_not_satisfy(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"], "extraction_expectation": {"treat_ambiguous_as_uncertain": False}},
            ],
        })
        text = "Date of Birth:\nApplication Date: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        # The date belongs to "Application Date", not "Date of Birth":
        # association is ambiguous -> uncertain, never satisfied.
        assert field_eval.outcome == "uncertain"

    def test_date_of_birth_not_satisfied_by_application_date(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence_combination": "all",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth", "dob"]},
                {"evidence_type": "date", "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"], "extraction_expectation": {"treat_ambiguous_as_uncertain": False}},
            ],
        })
        text = "Date of Birth:\nApplication Date: 20/11/2026"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "uncertain"

    def test_any_combination_evaluates_independently(self):
        schema = _schema_with_field({
            "field_id": "contact",
            "label": "Contact",
            "evidence_combination": "any",
            "evidence_specs": [
                {"evidence_type": "keyword", "patterns": ["date of birth"]},
                {"evidence_type": "keyword", "patterns": ["application date"]},
            ],
        })
        text = "Application Date: 20/11/2026"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "contact")
        # Any combination - each spec independent
        assert field_eval.outcome == "satisfied"


class TestExtractionExpectation:
    """Tests for ExtractionExpectation modifiers."""

    def test_min_matches_met(self):
        schema = _schema_with_field({
            "field_id": "names",
            "label": "Names",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["name"],
                "extraction_expectation": {"min_matches": 2},
            },
        })
        text = "First name: John\nLast name: Doe"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "names")
        assert field_eval.outcome == "satisfied"

    def test_min_matches_insufficient(self):
        schema = _schema_with_field({
            "field_id": "names",
            "label": "Names",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["name"],
                "extraction_expectation": {"min_matches": 3},
            },
        })
        text = "First name: John\nLast name: Doe"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "names")
        assert field_eval.outcome == "uncertain"

    def test_min_matches_zero_matches(self):
        schema = _schema_with_field({
            "field_id": "names",
            "label": "Names",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["fullname"],
                "extraction_expectation": {"min_matches": 2},
            },
        })
        text = "No names here"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "names")
        assert field_eval.outcome == "missing"

    def test_requires_adjacent_value_present(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["date of birth"],
                "extraction_expectation": {"requires_adjacent_value": True},
            },
        })
        text = "Date of Birth: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "satisfied"

    def test_requires_adjacent_value_missing(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["date of birth"],
                "extraction_expectation": {"requires_adjacent_value": True},
            },
        })
        text = "Date of Birth:"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "uncertain"

    def test_requires_adjacent_value_next_line(self):
        schema = _schema_with_field({
            "field_id": "dob",
            "label": "Date of Birth",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["date of birth"],
                "extraction_expectation": {"requires_adjacent_value": True},
            },
        })
        text = "Date of Birth:\n15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "dob")
        assert field_eval.outcome == "satisfied"

    def test_case_sensitive_true(self):
        schema = _schema_with_field({
            "field_id": "code",
            "label": "Code",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["ABC"],
                "extraction_expectation": {"case_sensitive": True},
            },
        })
        text = "Code: abc"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "code")
        assert field_eval.outcome == "missing"

    def test_case_sensitive_false(self):
        schema = _schema_with_field({
            "field_id": "code",
            "label": "Code",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["ABC"],
                "extraction_expectation": {"case_sensitive": False},
            },
        })
        text = "Code: abc"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "code")
        assert field_eval.outcome == "satisfied"

    def test_treat_ambiguous_as_uncertain_true(self):
        schema = _schema_with_field({
            "field_id": "date",
            "label": "Date",
            "evidence": {
                "evidence_type": "date",
                "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                "extraction_expectation": {"treat_ambiguous_as_uncertain": True},
            },
        })
        text = "Date: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "date")
        assert field_eval.outcome == "uncertain"

    def test_treat_ambiguous_as_uncertain_false(self):
        schema = _schema_with_field({
            "field_id": "date",
            "label": "Date",
            "evidence": {
                "evidence_type": "date",
                "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                "extraction_expectation": {"treat_ambiguous_as_uncertain": False},
            },
        })
        text = "Date: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "date")
        assert field_eval.outcome == "satisfied"


class TestEvidenceTypes:
    """Tests for each evidence type."""

    def test_keyword_evidence(self):
        schema = _schema_with_field({
            "field_id": "keyword_field",
            "label": "Keyword Field",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["important", "critical"],
            },
        })
        text = "This is an important document"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "keyword_field")
        assert field_eval.outcome == "satisfied"
        assert field_eval.evidence_type == "keyword"

    def test_regex_evidence(self):
        schema = _schema_with_field({
            "field_id": "regex_field",
            "label": "Regex Field",
            "evidence": {
                "evidence_type": "regex",
                "patterns": [r"\b[A-Z]{3}-\d{4}\b"],
            },
        })
        text = "Reference: ABC-1234"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "regex_field")
        assert field_eval.outcome == "satisfied"
        assert field_eval.evidence_type == "regex"

    def test_regex_is_case_insensitive_without_explicit_configuration(self):
        schema = _schema_with_field({
            "field_id": "regex_field",
            "label": "Regex Field",
            "evidence": {
                "evidence_type": "regex",
                "patterns": [r"\bABC-\d{4}\b"],
            },
        })

        result = evaluate_requirements(schema, "Reference: abc-1234")

        field_eval = next(
            field for field in result.field_evaluations
            if field.field_id == "regex_field"
        )
        assert field_eval.outcome == "satisfied"

    def test_regex_explicit_case_insensitive_configuration_is_respected(self):
        schema = _schema_with_field({
            "field_id": "regex_field",
            "label": "Regex Field",
            "evidence": {
                "evidence_type": "regex",
                "patterns": [r"\babc-\d{4}\b"],
                "extraction_expectation": {"case_sensitive": False},
            },
        })

        result = evaluate_requirements(schema, "Reference: ABC-1234")

        field_eval = next(
            field for field in result.field_evaluations
            if field.field_id == "regex_field"
        )
        assert field_eval.outcome == "satisfied"

    @pytest.mark.parametrize(
        "evidence_type",
        ["regex", "section_heading", "identifier", "date"],
    )
    @pytest.mark.parametrize(
        ("case_sensitive", "expected_outcome"),
        [(None, "satisfied"), (True, "missing"), (False, "satisfied")],
    )
    def test_regex_backed_evidence_types_share_case_sensitivity_policy(
        self, evidence_type, case_sensitive, expected_outcome
    ):
        extraction_expectation = {"treat_ambiguous_as_uncertain": False}
        if case_sensitive is not None:
            extraction_expectation["case_sensitive"] = case_sensitive
        schema = _schema_with_field({
            "field_id": "case_field",
            "label": "Case Field",
            "evidence": {
                "evidence_type": evidence_type,
                "patterns": [r"\bABC\b"],
                "extraction_expectation": extraction_expectation,
            },
        })

        result = evaluate_requirements(schema, "abc")

        field_eval = next(
            field for field in result.field_evaluations
            if field.field_id == "case_field"
        )
        assert field_eval.outcome == expected_outcome

    def test_invalid_regex_handled_gracefully(self):
        # Invalid regex is caught at schema validation time (fail-fast)
        with pytest.raises(ValidationError, match="Invalid regex pattern"):
            _schema_with_field({
                "field_id": "bad_regex",
                "label": "Bad Regex",
                "evidence": {
                    "evidence_type": "regex",
                    "patterns": ["[unclosed"],
                },
            })

    def test_section_heading_evidence(self):
        schema = _schema_with_field({
            "field_id": "section_field",
            "label": "Section Field",
            "evidence": {
                "evidence_type": "section_heading",
                "patterns": [r"\b(education|qualifications?)\b"],
            },
        })
        text = "EDUCATION\nBachelor of Science"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "section_field")
        assert field_eval.outcome == "satisfied"
        assert field_eval.evidence_type == "section_heading"

    def test_identifier_evidence(self):
        schema = _schema_with_field({
            "field_id": "id_field",
            "label": "ID Field",
            "evidence": {
                "evidence_type": "identifier",
                "patterns": [r"\b[A-Z]{2}\d{6}\b"],
            },
        })
        text = "ID: AB123456"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "id_field")
        assert field_eval.outcome == "uncertain"  # treat_ambiguous_as_uncertain defaults to True
        assert field_eval.evidence_type == "identifier"

    def test_identifier_evidence_not_ambiguous(self):
        schema = _schema_with_field({
            "field_id": "id_field",
            "label": "ID Field",
            "evidence": {
                "evidence_type": "identifier",
                "patterns": [r"\b[A-Z]{2}\d{6}\b"],
                "extraction_expectation": {"treat_ambiguous_as_uncertain": False},
            },
        })
        text = "ID: AB123456"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "id_field")
        assert field_eval.outcome == "satisfied"

    def test_date_evidence(self):
        schema = _schema_with_field({
            "field_id": "date_field",
            "label": "Date Field",
            "evidence": {
                "evidence_type": "date",
                "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
            },
        })
        text = "Date: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "date_field")
        assert field_eval.outcome == "uncertain"  # treat_ambiguous_as_uncertain defaults to True
        assert field_eval.evidence_type == "date"

    def test_date_evidence_not_ambiguous(self):
        schema = _schema_with_field({
            "field_id": "date_field",
            "label": "Date Field",
            "evidence": {
                "evidence_type": "date",
                "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                "extraction_expectation": {"treat_ambiguous_as_uncertain": False},
            },
        })
        text = "Date: 15/06/1990"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "date_field")
        assert field_eval.outcome == "satisfied"

    def test_unsupported_evidence_type_returns_uncertain(self):
        # Use evidence_specs to bypass schema validation which rejects 'composite'
        # Actually, schema validation allows 'composite' as an EvidenceType
        # but the evaluator doesn't implement it
        schema = _schema_with_field({
            "field_id": "composite_field",
            "label": "Composite Field",
            "evidence_specs": [
                {
                    "evidence_type": "composite",
                    "patterns": ["test"],
                }
            ],
            "evidence_combination": "any",
        })
        text = "test"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "composite_field")
        # Unsupported evidence type must never produce a false match.
        assert field_eval.outcome == "uncertain"


class TestConditionalRules:
    """Tests for conditional rule evaluation (two-pass)."""

    def test_field_present_trigger_satisfied(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {
                    "field_id": "trigger_field",
                    "label": "Trigger Field",
                    "evidence": {"evidence_type": "keyword", "patterns": ["trigger"]},
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "cond_rule",
                    "trigger": {"trigger_type": "field_present", "target": "trigger_field"},
                    "then_require_fields": [
                        {
                            "field_id": "cond_field",
                            "label": "Conditional Field",
                            "evidence": {"evidence_type": "keyword", "patterns": ["conditional"]},
                        }
                    ],
                }
            ],
        )
        text = "trigger\nconditional"
        result = evaluate_requirements(schema, text)

        trigger = next(f for f in result.field_evaluations if f.field_id == "trigger_field")
        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert trigger.outcome == "satisfied"
        assert cond.outcome == "satisfied"

        # Check conditional rule evaluation
        rule_eval = result.conditional_rule_evaluations[0]
        assert rule_eval.trigger_outcome == "satisfied"
        assert len(rule_eval.field_evaluations) == 1
        assert rule_eval.field_evaluations[0].outcome == "satisfied"

    def test_field_present_trigger_missing(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {
                    "field_id": "trigger_field",
                    "label": "Trigger Field",
                    "evidence": {"evidence_type": "keyword", "patterns": ["trigger"]},
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "cond_rule",
                    "trigger": {"trigger_type": "field_present", "target": "trigger_field"},
                    "then_require_fields": [
                        {
                            "field_id": "cond_field",
                            "label": "Conditional Field",
                            "evidence": {"evidence_type": "keyword", "patterns": ["conditional"]},
                        }
                    ],
                }
            ],
        )
        text = "nothing relevant here"
        result = evaluate_requirements(schema, text)

        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "not_applicable"
        assert "trigger not satisfied" in cond.reason.lower()

    def test_field_present_trigger_uncertain(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {
                    "field_id": "trigger_field",
                    "label": "Trigger Field",
                    "evidence": {
                        # Identifier evidence is ambiguous by default
                        # (treat_ambiguous_as_uncertain=True), producing an
                        # uncertain first-pass result for the trigger field.
                        "evidence_type": "identifier",
                        "patterns": [r"\bTRG-\d{4}\b"],
                    },
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "cond_rule",
                    "trigger": {"trigger_type": "field_present", "target": "trigger_field"},
                    "then_require_fields": [
                        {
                            "field_id": "cond_field",
                            "label": "Conditional Field",
                            "evidence": {"evidence_type": "keyword", "patterns": ["conditional"]},
                        }
                    ],
                }
            ],
        )
        text = "Ref: TRG-1234\nconditional"  # Trigger found but ambiguous
        result = evaluate_requirements(schema, text)

        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "uncertain"
        assert "trigger uncertain" in cond.reason.lower()

    def test_field_present_trigger_resolves_satisfied_alternative_option(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "document_type",
                    "label": "Document Type",
                    "options": [
                        {
                            "field_id": "option_a",
                            "label": "Option A",
                            "evidence": {
                                "evidence_type": "keyword",
                                "patterns": ["option a"],
                            },
                        },
                        {"field_id": "option_b", "label": "Option B"},
                    ],
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "option_a_requires_detail",
                    "trigger": {
                        "trigger_type": "field_present",
                        "target": "option_a",
                    },
                    "then_require_fields": [
                        {
                            "field_id": "required_detail",
                            "label": "Required Detail",
                            "evidence": {
                                "evidence_type": "keyword",
                                "patterns": ["detail"],
                            },
                        }
                    ],
                }
            ],
        )

        result = evaluate_requirements(schema, "option a")

        assert result.conditional_rule_evaluations[0].trigger_outcome == "satisfied"
        detail = next(
            field for field in result.field_evaluations
            if field.field_id == "required_detail"
        )
        assert detail.outcome == "missing"
        assert result.overall_decision == "needs_review"

    def test_field_present_trigger_resolves_missing_alternative_option(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "document_type",
                    "label": "Document Type",
                    "options": [
                        {
                            "field_id": "option_a",
                            "label": "Option A",
                            "evidence": {
                                "evidence_type": "keyword",
                                "patterns": ["option a"],
                            },
                        },
                        {"field_id": "option_b", "label": "Option B"},
                    ],
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "option_a_requires_detail",
                    "trigger": {
                        "trigger_type": "field_present",
                        "target": "option_a",
                    },
                    "then_require_fields": [
                        {"field_id": "required_detail", "label": "Required Detail"}
                    ],
                }
            ],
        )

        result = evaluate_requirements(schema, "unrelated text")

        assert result.conditional_rule_evaluations[0].trigger_outcome == "missing"
        detail = next(
            field for field in result.field_evaluations
            if field.field_id == "required_detail"
        )
        assert detail.outcome == "not_applicable"

    def test_field_present_trigger_resolves_uncertain_alternative_option(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "document_type",
                    "label": "Document Type",
                    "options": [
                        {
                            "field_id": "option_a",
                            "label": "Option A",
                            "evidence": {
                                "evidence_type": "date",
                                "patterns": [r"\b\d{2}/\d{2}/\d{4}\b"],
                            },
                        },
                        {"field_id": "option_b", "label": "Option B"},
                    ],
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "option_a_requires_detail",
                    "trigger": {
                        "trigger_type": "field_present",
                        "target": "option_a",
                    },
                    "then_require_fields": [
                        {"field_id": "required_detail", "label": "Required Detail"}
                    ],
                }
            ],
        )

        result = evaluate_requirements(schema, "15/06/1990")

        assert result.conditional_rule_evaluations[0].trigger_outcome == "uncertain"
        detail = next(
            field for field in result.field_evaluations
            if field.field_id == "required_detail"
        )
        assert detail.outcome == "uncertain"

    def test_keyword_present_trigger(self):
        schema = _valid_active_schema(
            mandatory_fields=[],
            conditional_rules=[
                {
                    "rule_id": "keyword_rule",
                    "trigger": {"trigger_type": "keyword_present", "target": r"\bspecial\b"},
                    "then_require_fields": [
                        {
                            "field_id": "cond_field",
                            "label": "Conditional Field",
                            "evidence": {"evidence_type": "keyword", "patterns": ["conditional"]},
                        }
                    ],
                }
            ],
        )
        text = "This is a special document with conditional requirements"
        result = evaluate_requirements(schema, text)

        rule_eval = result.conditional_rule_evaluations[0]
        assert rule_eval.trigger_outcome == "satisfied"
        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "satisfied"

    def test_keyword_present_trigger_not_found(self):
        schema = _valid_active_schema(
            mandatory_fields=[],
            conditional_rules=[
                {
                    "rule_id": "keyword_rule",
                    "trigger": {"trigger_type": "keyword_present", "target": r"\bspecial\b"},
                    "then_require_fields": [
                        {
                            "field_id": "cond_field",
                            "label": "Conditional Field",
                            "evidence": {"evidence_type": "keyword", "patterns": ["conditional"]},
                        }
                    ],
                }
            ],
        )
        text = "This is a normal document"
        result = evaluate_requirements(schema, text)

        rule_eval = result.conditional_rule_evaluations[0]
        assert rule_eval.trigger_outcome == "missing"
        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "not_applicable"

    def test_invalid_field_reference_rejected_at_schema_level(self):
        with pytest.raises(ValidationError, match="independently evaluated fields"):
            _valid_active_schema(
                conditional_rules=[
                    {
                        "rule_id": "self_ref",
                        "trigger": {"trigger_type": "field_present", "target": "cond_field"},
                        "then_require_fields": [
                            {"field_id": "cond_field", "label": "Conditional Field"}
                        ],
                    }
                ],
            )

    def test_chained_conditional_dependency_rejected(self):
        with pytest.raises(ValidationError, match="independently evaluated fields"):
            _valid_active_schema(
                mandatory_fields=[
                    {"field_id": "ind_field", "label": "Independent", "evidence": {"evidence_type": "keyword", "patterns": ["ind"]}},
                ],
                conditional_rules=[
                    {
                        "rule_id": "rule_1",
                        "trigger": {"trigger_type": "field_present", "target": "ind_field"},
                        "then_require_fields": [
                            {"field_id": "cond_a", "label": "Cond A", "evidence": {"evidence_type": "keyword", "patterns": ["a"]}},
                        ],
                    },
                    {
                        "rule_id": "rule_2",
                        "trigger": {"trigger_type": "field_present", "target": "cond_a"},
                        "then_require_fields": [
                            {"field_id": "cond_b", "label": "Cond B", "evidence": {"evidence_type": "keyword", "patterns": ["b"]}},
                        ],
                    },
                ],
            )

    def test_optional_field_referenced_by_condition(self):
        schema = _valid_active_schema(
            optional_fields=[
                {
                    "field_id": "opt_field",
                    "label": "Optional Field",
                    "evidence": {"evidence_type": "keyword", "patterns": ["optional"]},
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "opt_rule",
                    "trigger": {"trigger_type": "field_present", "target": "opt_field"},
                    "then_require_fields": [
                        {"field_id": "cond_field", "label": "Conditional Field", "evidence": {"evidence_type": "keyword", "patterns": ["cond"]}},
                    ],
                },
            ],
        )
        text = "optional cond"
        result = evaluate_requirements(schema, text)

        rule_eval = result.conditional_rule_evaluations[0]
        assert rule_eval.trigger_outcome == "satisfied"
        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "satisfied"

    def test_optional_field_missing_referenced_by_condition(self):
        schema = _valid_active_schema(
            optional_fields=[
                {
                    "field_id": "opt_field",
                    "label": "Optional Field",
                    "evidence": {"evidence_type": "keyword", "patterns": ["optional"]},
                }
            ],
            conditional_rules=[
                {
                    "rule_id": "opt_rule",
                    "trigger": {"trigger_type": "field_present", "target": "opt_field"},
                    "then_require_fields": [
                        {"field_id": "cond_field", "label": "Conditional Field", "evidence": {"evidence_type": "keyword", "patterns": ["cond"]}},
                    ],
                },
            ],
        )
        text = "nothing relevant here"
        result = evaluate_requirements(schema, text)

        rule_eval = result.conditional_rule_evaluations[0]
        assert rule_eval.trigger_outcome == "missing"
        cond = next(f for f in result.field_evaluations if f.field_id == "cond_field")
        assert cond.outcome == "not_applicable"


class TestAlternativeGroups:
    """Tests for alternative group evaluation."""

    def test_min_required_satisfied(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "contact_group",
                    "label": "Contact Methods",
                    "min_required": 1,
                    "options": [
                        {"field_id": "email", "label": "Email", "evidence": {"evidence_type": "keyword", "patterns": ["email"]}},
                        {"field_id": "phone", "label": "Phone", "evidence": {"evidence_type": "keyword", "patterns": ["phone"]}},
                    ],
                }
            ],
        )
        text = "Email: test@example.com"
        result = evaluate_requirements(schema, text)

        group_eval = result.alternative_group_evaluations[0]
        assert group_eval.outcome == "satisfied"
        assert group_eval.satisfied_count == 1
        assert group_eval.uncertain_count == 0

    def test_insufficient_satisfied_but_uncertain_may_meet_minimum(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "contact_group",
                    "label": "Contact Methods",
                    "min_required": 2,
                    "options": [
                        {"field_id": "email", "label": "Email", "evidence": {"evidence_type": "keyword", "patterns": ["email"]}},
                        # Identifier evidence is ambiguous by default,
                        # producing an uncertain option even on a match.
                        {"field_id": "ref_code", "label": "Reference Code", "evidence": {"evidence_type": "identifier", "patterns": [r"\bREF-\d{3}\b"]}},
                    ],
                }
            ],
        )
        text = "Email: test@example.com\nRef: REF-123"  # Email satisfied, ref uncertain
        result = evaluate_requirements(schema, text)

        group_eval = result.alternative_group_evaluations[0]
        assert group_eval.outcome == "uncertain"
        assert group_eval.satisfied_count == 1
        assert group_eval.uncertain_count == 1

    def test_even_satisfied_plus_uncertain_cannot_meet_minimum(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "contact_group",
                    "label": "Contact Methods",
                    "min_required": 3,
                    "options": [
                        {"field_id": "email", "label": "Email", "evidence": {"evidence_type": "keyword", "patterns": ["email"]}},
                        {"field_id": "phone", "label": "Phone", "evidence": {"evidence_type": "keyword", "patterns": ["phone"]}},
                        # Identifier evidence is ambiguous by default.
                        {"field_id": "ref_code", "label": "Reference Code", "evidence": {"evidence_type": "identifier", "patterns": [r"\bREF-\d{3}\b"]}},
                    ],
                }
            ],
        )
        text = "Email: test@example.com\nRef: REF-123"
        result = evaluate_requirements(schema, text)

        group_eval = result.alternative_group_evaluations[0]
        # Only 1 satisfied + 1 uncertain = 2, cannot meet minimum 3.
        assert group_eval.outcome == "missing"
        assert group_eval.satisfied_count == 1
        assert group_eval.uncertain_count == 1

    def test_optional_fields_do_not_influence_group_counts(self):
        schema = _valid_active_schema(
            optional_fields=[
                {"field_id": "opt_field", "label": "Optional", "evidence": {"evidence_type": "keyword", "patterns": ["optional"]}},
            ],
            alternative_groups=[
                {
                    "group_id": "group",
                    "label": "Group",
                    "min_required": 1,
                    "options": [
                        {"field_id": "email", "label": "Email", "evidence": {"evidence_type": "keyword", "patterns": ["email"]}},
                        {"field_id": "phone", "label": "Phone", "evidence": {"evidence_type": "keyword", "patterns": ["phone"]}},
                    ],
                }
            ],
        )
        text = "optional"  # Optional field satisfied but not in group
        result = evaluate_requirements(schema, text)

        group_eval = result.alternative_group_evaluations[0]
        # Group should be missing since neither email nor phone found
        assert group_eval.outcome == "missing"


class TestOverallDecision:
    """Tests for overall evaluation decision logic."""

    def test_all_mandatory_satisfied_matched(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {"field_id": "field1", "label": "Field 1", "evidence": {"evidence_type": "keyword", "patterns": ["one"]}},
                {"field_id": "field2", "label": "Field 2", "evidence": {"evidence_type": "keyword", "patterns": ["two"]}},
            ],
        )
        text = "one two"
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "matched"
        assert "All mandatory requirements satisfied" in result.overall_reason

    def test_mandatory_missing_needs_review(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {"field_id": "field1", "label": "Field 1", "evidence": {"evidence_type": "keyword", "patterns": ["one"]}},
                {"field_id": "field2", "label": "Field 2", "evidence": {"evidence_type": "keyword", "patterns": ["two"]}},
            ],
        )
        text = "one"
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "needs_review"
        assert "missing" in result.overall_reason.lower()

    def test_mandatory_uncertain_needs_review(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                # Identifier evidence is ambiguous by default, producing an
                # uncertain mandatory field even on a match.
                {"field_id": "field1", "label": "Field 1", "evidence": {"evidence_type": "identifier", "patterns": [r"\bID-\d{4}\b"]}},
            ],
        )
        text = "ID: ID-1234"
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "needs_review"
        assert "uncertain" in result.overall_reason.lower()

    def test_alternative_group_missing_needs_review(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "group",
                    "label": "Group",
                    "min_required": 1,
                    "options": [
                        {"field_id": "opt1", "label": "Option 1", "evidence": {"evidence_type": "keyword", "patterns": ["one"]}},
                        {"field_id": "opt2", "label": "Option 2", "evidence": {"evidence_type": "keyword", "patterns": ["two"]}},
                    ],
                }
            ],
        )
        text = "neither"
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "needs_review"
        assert "missing" in result.overall_reason.lower()

    def test_alternative_group_uncertain_needs_review(self):
        schema = _valid_active_schema(
            alternative_groups=[
                {
                    "group_id": "group",
                    "label": "Group",
                    "min_required": 2,
                    "options": [
                        {"field_id": "opt1", "label": "Option 1", "evidence": {"evidence_type": "keyword", "patterns": ["one"]}},
                        # Identifier evidence is ambiguous by default.
                        {"field_id": "opt2", "label": "Option 2", "evidence": {"evidence_type": "identifier", "patterns": [r"\bTWO-\d{3}\b"]}},
                    ],
                }
            ],
        )
        text = "one TWO-456"
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "needs_review"
        assert "uncertain" in result.overall_reason.lower()

    def test_conditional_mandatory_missing_needs_review(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {"field_id": "trigger", "label": "Trigger", "evidence": {"evidence_type": "keyword", "patterns": ["trigger"]}},
            ],
            conditional_rules=[
                {
                    "rule_id": "rule",
                    "trigger": {"trigger_type": "field_present", "target": "trigger"},
                    "then_require_fields": [
                        {"field_id": "cond", "label": "Conditional", "evidence": {"evidence_type": "keyword", "patterns": ["cond"]}},
                    ],
                },
            ],
        )
        text = "trigger"  # Trigger satisfied but conditional missing
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "needs_review"
        assert "missing" in result.overall_reason.lower()

    def test_optional_fields_do_not_block_pass(self):
        schema = _valid_active_schema(
            mandatory_fields=[
                {"field_id": "mandatory", "label": "Mandatory", "evidence": {"evidence_type": "keyword", "patterns": ["required"]}},
            ],
            optional_fields=[
                {"field_id": "optional", "label": "Optional", "evidence": {"evidence_type": "keyword", "patterns": ["optional"]}},
            ],
        )
        text = "required"  # Optional missing
        result = evaluate_requirements(schema, text)
        assert result.overall_decision == "matched"


class TestPrivacyAndTraceability:
    """Tests for privacy-safe evidence tracing."""

    def test_max_three_snippets_per_field(self):
        schema = _schema_with_field({
            "field_id": "multi",
            "label": "Multi",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["item"],
            },
        })
        text = "item 1\nitem 2\nitem 3\nitem 4\nitem 5"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "multi")
        assert len(field_eval.evidence_snippets) <= 3

    def test_snippet_length_capped_at_120(self):
        schema = _schema_with_field({
            "field_id": "long",
            "label": "Long",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["x" * 200],
            },
        })
        text = "x" * 200
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "long")
        for snippet in field_eval.evidence_snippets:
            assert len(snippet) <= 123  # 120 + "..."

    def test_email_local_part_redacted(self):
        schema = _schema_with_field({
            "field_id": "email",
            "label": "Email",
            "evidence": {
                "evidence_type": "regex",
                "patterns": [r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"],
            },
        })
        text = "Contact: john.doe@example.com"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "email")
        for snippet in field_eval.evidence_snippets:
            assert "[REDACTED]@" in snippet
            assert "john.doe" not in snippet

    def test_six_or_more_digits_redacted(self):
        schema = _schema_with_field({
            "field_id": "number",
            "label": "Number",
            "evidence": {
                "evidence_type": "regex",
                "patterns": [r"\b\d{8,}\b"],
            },
        })
        text = "ID: 12345678"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "number")
        for snippet in field_eval.evidence_snippets:
            assert "[REDACTED]" in snippet
            assert "12345678" not in snippet

    def test_match_locations_included(self):
        schema = _schema_with_field({
            "field_id": "loc",
            "label": "Location",
            "evidence": {
                "evidence_type": "keyword",
                "patterns": ["target"],
            },
        })
        text = "target"
        result = evaluate_requirements(schema, text)

        field_eval = next(f for f in result.field_evaluations if f.field_id == "loc")
        assert len(field_eval.match_locations) > 0
        loc = field_eval.match_locations[0]
        assert "line_idx" in loc
        assert "char_start" in loc
        assert "char_end" in loc

    @pytest.mark.parametrize("separator", ["\r\n", "\x85", "\u2028", "\u2029"])
    def test_line_offsets_preserve_original_separators(self, separator):
        text = f"prefix{separator}target"

        assert _get_lines_with_offsets(text) == [
            (0, "prefix"),
            (len("prefix") + len(separator), "target"),
        ]


class TestDraftSchemaHandling:
    """Tests for draft/inactive schema handling."""

    def test_draft_schema_raises_error(self):
        schema = CategoryRequirementSchema(
            category="DraftCat",
            schema_version="1.0.0",
            schema_status="draft",
            mandatory_fields=[
                FieldSpec(
                    field_id="field",
                    label="Field",
                    evidence=EvidenceSpec(evidence_type="keyword", patterns=["test"]),
                )
            ],
        )
        with pytest.raises(ValueError, match="not active"):
            evaluate_requirements(schema, "test")

    def test_disabled_schema_raises_error(self):
        schema = CategoryRequirementSchema(
            category="DisabledCat",
            schema_version="1.0.0",
            schema_status="disabled",
            mandatory_fields=[
                FieldSpec(
                    field_id="field",
                    label="Field",
                    evidence=EvidenceSpec(evidence_type="keyword", patterns=["test"]),
                )
            ],
        )
        with pytest.raises(ValueError, match="not active"):
            evaluate_requirements(schema, "test")


class TestSchemaValidation:
    """Tests for schema validation edge cases."""

    def test_duplicate_field_ids_rejected(self):
        with pytest.raises(ValidationError, match="Duplicate field_id"):
            _valid_active_schema(
                mandatory_fields=[
                    {"field_id": "dup", "label": "First", "evidence": {"evidence_type": "keyword", "patterns": ["a"]}},
                    {"field_id": "dup", "label": "Second", "evidence": {"evidence_type": "keyword", "patterns": ["b"]}},
                ],
            )

    def test_conditional_rule_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="unknown field_id"):
            _valid_active_schema(
                conditional_rules=[
                    {
                        "rule_id": "rule",
                        "trigger": {"trigger_type": "field_present", "target": "nonexistent"},
                        "then_require_fields": [{"field_id": "cond", "label": "Cond"}],
                    }
                ],
            )


class TestEvaluatorIntegration:
    """Integration-style tests for the evaluator."""

    def test_complex_resume_like_schema(self):
        """Test a schema resembling a resume with multiple fields."""
        schema = _valid_active_schema(
            mandatory_fields=[
                {
                    "field_id": "name",
                    "label": "Full Name",
                    "evidence": {"evidence_type": "keyword", "patterns": ["john doe"]},
                },
                {
                    "field_id": "email",
                    "label": "Email",
                    "evidence": {
                        "evidence_type": "regex",
                        "patterns": [r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"],
                    },
                },
            ],
            alternative_groups=[
                {
                    "group_id": "education",
                    "label": "Education",
                    "min_required": 1,
                    "options": [
                        {"field_id": "degree", "label": "Degree", "evidence": {"evidence_type": "keyword", "patterns": ["bachelor", "master", "phd"]}},
                        {"field_id": "cert", "label": "Certification", "evidence": {"evidence_type": "keyword", "patterns": ["certified", "certificate"]}},
                    ],
                },
            ],
            conditional_rules=[
                {
                    "rule_id": "exp_rule",
                    "trigger": {"trigger_type": "keyword_present", "target": r"\b(experience|work history)\b"},
                    "then_require_fields": [
                        {"field_id": "role", "label": "Role", "evidence": {"evidence_type": "keyword", "patterns": ["engineer", "developer", "manager"]}},
                    ],
                },
            ],
        )
        text = """
        John Doe
        Email: john.doe@example.com
        Experience: Software Engineer at Tech Corp
        Bachelor of Science in Computer Science
        """
        result = evaluate_requirements(schema, text)

        # All mandatory satisfied
        name = next(f for f in result.field_evaluations if f.field_id == "name")
        email = next(f for f in result.field_evaluations if f.field_id == "email")
        assert name.outcome == "satisfied"
        assert email.outcome == "satisfied"
        # Email snippet must have the local part redacted
        assert email.evidence_snippets
        assert all("john.doe" not in s for s in email.evidence_snippets)

        # Alternative group satisfied
        group = result.alternative_group_evaluations[0]
        assert group.outcome == "satisfied"

        # Conditional rule triggered
        rule = result.conditional_rule_evaluations[0]
        assert rule.trigger_outcome == "satisfied"
        role = next(f for f in result.field_evaluations if f.field_id == "role")
        assert role.outcome == "satisfied"

        # Overall matched
        assert result.overall_decision == "matched"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])