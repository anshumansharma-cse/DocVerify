"""
Typed, declarative requirement schema models for DocVerify (Phase 2B).

Defines WHAT information a document category expects (logical fields,
alternative groups, conditional rules) separately from HOW presence may be
recognised (evidence specifications and extraction expectations).

Actual document evaluation belongs to Phase 2C.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

SchemaStatus = Literal["draft", "active", "disabled"]
EvidenceType = Literal[
    "keyword",
    "regex",
    "section_heading",
    "identifier",
    "date",
    "composite",
]
TriggerType = Literal["field_present", "keyword_present", "extension_in"]


class ExtractionExpectation(BaseModel):
    """Expectations controlling how evidence signals should be interpreted in Phase 2C."""

    min_matches: int = Field(default=1, ge=1)
    requires_adjacent_value: bool = False
    case_sensitive: bool = False
    treat_ambiguous_as_uncertain: bool = True


class EvidenceSpec(BaseModel):
    """Describes HOW a logical field's presence may be recognised."""

    evidence_type: EvidenceType
    patterns: list[str] = Field(default_factory=list)
    extraction_expectation: ExtractionExpectation = Field(
        default_factory=ExtractionExpectation
    )

    @model_validator(mode="after")
    def _validate_patterns(self) -> "EvidenceSpec":
        cleaned = [p.strip() for p in self.patterns if isinstance(p, str) and p.strip()]
        if len(cleaned) != len(self.patterns):
            raise ValueError("Evidence patterns must be non-empty strings.")

        if self.evidence_type in {"regex", "section_heading", "identifier", "date"}:
            if not cleaned:
                raise ValueError(
                    f"evidence_type='{self.evidence_type}' requires at least one pattern."
                )
            for pattern in cleaned:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex pattern '{pattern}': {exc}"
                    ) from exc

        return self


class FieldSpec(BaseModel):
    """Logical requirement describing WHAT information is expected."""

    field_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    evidence: EvidenceSpec | None = None
    evidence_specs: list[EvidenceSpec] = Field(default_factory=list)
    evidence_combination: Literal["all", "any"] = "all"

    def resolved_evidence_specs(self) -> list[EvidenceSpec]:
        """Return effective list of EvidenceSpec items for this field."""
        if self.evidence is not None:
            return [self.evidence]
        return list(self.evidence_specs)

    @model_validator(mode="after")
    def _normalize_fields(self) -> "FieldSpec":
        self.field_id = self.field_id.strip()
        self.label = self.label.strip()
        if not self.field_id or not self.label:
            raise ValueError("field_id and label must not be blank.")
        if self.evidence is not None and self.evidence_specs:
            raise ValueError(
                f"FieldSpec '{self.field_id}' cannot specify both "
                "'evidence' and 'evidence_specs'."
            )
        return self


class AlternativeGroup(BaseModel):
    """A group of alternative fields where at least `min_required` must be satisfied."""

    group_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""
    options: list[FieldSpec] = Field(min_length=2)
    min_required: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_group(self) -> "AlternativeGroup":
        self.group_id = self.group_id.strip()
        self.label = self.label.strip()
        if self.min_required > len(self.options):
            raise ValueError(
                f"AlternativeGroup '{self.group_id}' min_required ({self.min_required}) "
                f"cannot exceed number of options ({len(self.options)})."
            )
        return self


class ConditionalTrigger(BaseModel):
    """Deterministic trigger for a conditional requirement rule."""

    trigger_type: TriggerType
    target: str | list[str]

    @model_validator(mode="after")
    def _validate_trigger(self) -> "ConditionalTrigger":
        if self.trigger_type == "extension_in":
            if not isinstance(self.target, list) or not self.target:
                raise ValueError(
                    "extension_in trigger requires a non-empty list of extensions."
                )
            normalized = [ext.strip().lower() for ext in self.target if ext.strip()]
            if len(normalized) != len(self.target):
                raise ValueError("Extensions in extension_in trigger must be non-empty.")
            self.target = normalized
        else:
            if not isinstance(self.target, str) or not self.target.strip():
                raise ValueError(
                    f"{self.trigger_type} trigger requires a non-empty string target."
                )
            self.target = self.target.strip()
            if self.trigger_type == "keyword_present":
                try:
                    re.compile(self.target)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex in keyword_present trigger '{self.target}': {exc}"
                    ) from exc
        return self


class ConditionalRule(BaseModel):
    """Deterministic rule: when `trigger` holds, `then_require_fields` apply."""

    rule_id: str = Field(min_length=1)
    description: str = ""
    trigger: ConditionalTrigger
    then_require_fields: list[FieldSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _normalize_rule(self) -> "ConditionalRule":
        self.rule_id = self.rule_id.strip()
        if not self.rule_id:
            raise ValueError("rule_id must not be blank.")
        return self


class CategoryRequirementSchema(BaseModel):
    """Complete declarative requirement schema for a document category."""

    category: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    schema_status: SchemaStatus = "draft"
    description: str = ""
    mandatory_fields: list[FieldSpec] = Field(default_factory=list)
    optional_fields: list[FieldSpec] = Field(default_factory=list)
    alternative_groups: list[AlternativeGroup] = Field(default_factory=list)
    conditional_rules: list[ConditionalRule] = Field(default_factory=list)

    @property
    def is_evaluation_eligible(self) -> bool:
        """Only active schemas are eligible for Phase 2C evaluation."""
        return self.schema_status == "active"

    @model_validator(mode="after")
    def _validate_schema_integrity(self) -> "CategoryRequirementSchema":
        self.category = self.category.strip()
        self.schema_version = self.schema_version.strip()

        seen_field_ids: set[str] = set()
        independent_fields: list[FieldSpec] = [
            *self.mandatory_fields,
            *self.optional_fields,
        ]
        for group in self.alternative_groups:
            independent_fields.extend(group.options)

        for field in independent_fields:
            if field.field_id in seen_field_ids:
                raise ValueError(
                    f"Duplicate field_id '{field.field_id}' in schema for '{self.category}'."
                )
            seen_field_ids.add(field.field_id)

        independent_field_ids = set(seen_field_ids)

        for rule in self.conditional_rules:
            for field in rule.then_require_fields:
                if field.field_id in seen_field_ids:
                    raise ValueError(
                        f"Duplicate field_id '{field.field_id}' in schema for '{self.category}'."
                    )
                seen_field_ids.add(field.field_id)

        seen_group_ids: set[str] = set()
        for group in self.alternative_groups:
            if group.group_id in seen_group_ids:
                raise ValueError(
                    f"Duplicate group_id '{group.group_id}' in schema for '{self.category}'."
                )
            seen_group_ids.add(group.group_id)

        seen_rule_ids: set[str] = set()
        for rule in self.conditional_rules:
            if rule.rule_id in seen_rule_ids:
                raise ValueError(
                    f"Duplicate rule_id '{rule.rule_id}' in schema for '{self.category}'."
                )
            seen_rule_ids.add(rule.rule_id)

            if rule.trigger.trigger_type == "field_present":
                target_id = rule.trigger.target
                if target_id not in independent_field_ids:
                    if target_id in seen_field_ids:
                        raise ValueError(
                            f"ConditionalRule '{rule.rule_id}' cannot reference conditional "
                            f"field_id '{target_id}'; only independently evaluated fields "
                            "are permitted."
                        )
                    raise ValueError(
                        f"ConditionalRule '{rule.rule_id}' references unknown "
                        f"field_id '{target_id}'."
                    )

        return self
