"""
Phase 2C: Requirement Evaluation Engine for DocVerify.

Evaluates extracted document text against an active category requirement schema.
Produces explainable, traceable results with conservative outcomes.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from services.requirement_schema import (
    CategoryRequirementSchema,
    ConditionalRule,
    EvidenceSpec,
    EvidenceType,
    ExtractionExpectation,
    FieldSpec,
    TriggerType,
)

FieldOutcome = Literal["satisfied", "missing", "uncertain", "not_applicable"]
EvidenceOutcome = Literal["satisfied", "missing", "uncertain"]

MAX_SNIPPETS_PER_FIELD = 3
MAX_SNIPPET_LENGTH = 120
EMAIL_LOCAL_PART_PATTERN = re.compile(r"([A-Za-z0-9._%+-]+)@")
LONG_DIGIT_PATTERN = re.compile(r"\d{6,}")
FORMATTED_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[ -]?)?"
    r"(?:\(\d{2,4}\)|\d{3,5})"
    r"(?:[ -]\d{3,5}[ -]\d{3,4}|[ -]\d{4,5})(?!\d)"
)


def _redact_snippet(text: str) -> str:
    """Apply privacy redactions to a snippet."""
    text = EMAIL_LOCAL_PART_PATTERN.sub("[REDACTED]@", text)
    text = FORMATTED_PHONE_PATTERN.sub("[REDACTED]", text)
    text = LONG_DIGIT_PATTERN.sub("[REDACTED]", text)
    return text


def _truncate_snippet(text: str, max_len: int = MAX_SNIPPET_LENGTH) -> str:
    """Truncate snippet to max length, preserving word boundaries where possible."""
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    ellipsis = "..."
    if max_len <= len(ellipsis):
        return ellipsis[:max_len]

    content_limit = max_len - len(ellipsis)
    truncated = text[:content_limit]
    last_space = truncated.rfind(" ")
    if last_space > content_limit * 0.7:
        return truncated[:last_space] + ellipsis
    return truncated + ellipsis


def _clean_snippet(text: str) -> str:
    """Clean and redact a snippet for storage."""
    text = " ".join(text.split())
    text = _redact_snippet(text)
    return _truncate_snippet(text)


def _get_lines_with_offsets(text: str) -> list[tuple[int, str]]:
    """Split text into lines with their starting character offsets."""
    lines = []
    offset = 0
    line_separators = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    for raw_line in text.splitlines(keepends=True):
        if raw_line.endswith("\r\n"):
            line = raw_line[:-2]
        elif raw_line.endswith(tuple(line_separators)):
            line = raw_line[:-1]
        else:
            line = raw_line
        lines.append((offset, line))
        offset += len(raw_line)
    return lines


def _find_next_non_empty_line(lines: list[tuple[int, str]], start_idx: int) -> tuple[int, str] | None:
    """Find the next non-empty line after start_idx. Returns (line_idx, line_text)."""
    for i in range(start_idx + 1, len(lines)):
        if lines[i][1].strip():
            return (i, lines[i][1])
    return None


@dataclass
class EvidenceMatch:
    """Represents a single evidence match with location info."""
    evidence_spec: EvidenceSpec
    matched_text: str
    line_idx: int
    line_offset: int
    char_start: int
    char_end: int
    outcome: EvidenceOutcome
    reason: str


@dataclass
class FieldEvaluation:
    """Result of evaluating a single logical field."""
    field_id: str
    label: str
    outcome: FieldOutcome
    reason: str
    evidence_type: str | None = None
    evidence_snippets: list[str] = field(default_factory=list)
    match_locations: list[dict] = field(default_factory=list)


@dataclass
class AlternativeGroupEvaluation:
    """Result of evaluating an alternative group."""
    group_id: str
    label: str
    outcome: FieldOutcome
    reason: str
    satisfied_count: int = 0
    uncertain_count: int = 0
    option_evaluations: list[FieldEvaluation] = field(default_factory=list)


@dataclass
class ConditionalRuleEvaluation:
    """Result of evaluating a conditional rule."""
    rule_id: str
    description: str
    trigger_outcome: EvidenceOutcome
    trigger_reason: str
    field_evaluations: list[FieldEvaluation] = field(default_factory=list)


@dataclass
class RequirementEvaluationResult:
    """Complete result of requirement evaluation."""
    category: str
    schema_version: str
    schema_status: str
    field_evaluations: list[FieldEvaluation] = field(default_factory=list)
    alternative_group_evaluations: list[AlternativeGroupEvaluation] = field(default_factory=list)
    conditional_rule_evaluations: list[ConditionalRuleEvaluation] = field(default_factory=list)
    overall_decision: str = "needs_review"
    overall_reason: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "category": self.category,
            "schema_version": self.schema_version,
            "schema_status": self.schema_status,
            "field_evaluations": [
                {
                    "field_id": fe.field_id,
                    "label": fe.label,
                    "outcome": fe.outcome,
                    "reason": fe.reason,
                    "evidence_type": fe.evidence_type,
                    "evidence_snippets": fe.evidence_snippets,
                    "match_locations": fe.match_locations,
                }
                for fe in self.field_evaluations
            ],
            "alternative_group_evaluations": [
                {
                    "group_id": age.group_id,
                    "label": age.label,
                    "outcome": age.outcome,
                    "reason": age.reason,
                    "satisfied_count": age.satisfied_count,
                    "uncertain_count": age.uncertain_count,
                    "option_evaluations": [
                        {
                            "field_id": oe.field_id,
                            "label": oe.label,
                            "outcome": oe.outcome,
                            "reason": oe.reason,
                            "evidence_type": oe.evidence_type,
                            "evidence_snippets": oe.evidence_snippets,
                            "match_locations": oe.match_locations,
                        }
                        for oe in age.option_evaluations
                    ],
                }
                for age in self.alternative_group_evaluations
            ],
            "conditional_rule_evaluations": [
                {
                    "rule_id": cre.rule_id,
                    "description": cre.description,
                    "trigger_outcome": cre.trigger_outcome,
                    "trigger_reason": cre.trigger_reason,
                    "field_evaluations": [
                        {
                            "field_id": fe.field_id,
                            "label": fe.label,
                            "outcome": fe.outcome,
                            "reason": fe.reason,
                            "evidence_type": fe.evidence_type,
                            "evidence_snippets": fe.evidence_snippets,
                            "match_locations": fe.match_locations,
                        }
                        for fe in cre.field_evaluations
                    ],
                }
                for cre in self.conditional_rule_evaluations
            ],
            "overall_decision": self.overall_decision,
            "overall_reason": self.overall_reason,
        }


class RequirementEvaluator:
    """
    Pure requirement evaluation engine.

    Evaluates extracted document text against a requirement schema without
    any side effects (no DB, no network, no file I/O).
    """

    def __init__(self, schema: CategoryRequirementSchema, document_text: str):
        if not schema.is_evaluation_eligible:
            raise ValueError(
                f"Schema for '{schema.category}' is not active "
                f"(status: {schema.schema_status}). Only active schemas "
                "are eligible for evaluation."
            )

        self.schema = schema
        self.document_text = document_text
        self.lines = _get_lines_with_offsets(document_text)

        self.independent_field_results: dict[str, FieldEvaluation] = {}
        self.alternative_group_results: dict[str, AlternativeGroupEvaluation] = {}

    def evaluate(self) -> RequirementEvaluationResult:
        """Run the complete two-pass evaluation."""
        result = RequirementEvaluationResult(
            category=self.schema.category,
            schema_version=self.schema.schema_version,
            schema_status=self.schema.schema_status,
        )

        self._pass1_independent_fields(result)
        self._pass1_alternative_groups(result)
        self._pass2_conditional_rules(result)
        self._determine_overall_decision(result)

        return result

    def _pass1_independent_fields(self, result: RequirementEvaluationResult) -> None:
        """Pass 1: Evaluate mandatory and optional fields independently."""
        for field_spec in self.schema.mandatory_fields:
            eval_result = self._evaluate_field(field_spec, is_mandatory=True)
            self.independent_field_results[field_spec.field_id] = eval_result
            result.field_evaluations.append(eval_result)

        for field_spec in self.schema.optional_fields:
            eval_result = self._evaluate_field(field_spec, is_mandatory=False)
            self.independent_field_results[field_spec.field_id] = eval_result
            result.field_evaluations.append(eval_result)

    def _pass1_alternative_groups(self, result: RequirementEvaluationResult) -> None:
        """Pass 1: Evaluate alternative groups."""
        for group in self.schema.alternative_groups:
            group_eval = self._evaluate_alternative_group(group)
            self.alternative_group_results[group.group_id] = group_eval
            for option_eval in group_eval.option_evaluations:
                self.independent_field_results[option_eval.field_id] = option_eval
            result.alternative_group_evaluations.append(group_eval)

    def _pass2_conditional_rules(self, result: RequirementEvaluationResult) -> None:
        """Pass 2: Evaluate conditional rules using Pass 1 results."""
        for rule in self.schema.conditional_rules:
            rule_eval = self._evaluate_conditional_rule(rule)
            result.conditional_rule_evaluations.append(rule_eval)
            for fe in rule_eval.field_evaluations:
                result.field_evaluations.append(fe)

    def _evaluate_field(
        self,
        field_spec: FieldSpec,
        is_mandatory: bool = False,
    ) -> FieldEvaluation:
        """Evaluate a single logical field against the document text."""
        evidence_specs = field_spec.resolved_evidence_specs()

        if not evidence_specs:
            return FieldEvaluation(
                field_id=field_spec.field_id,
                label=field_spec.label,
                outcome="uncertain",
                reason="No evidence specification configured for this field.",
            )

        if field_spec.evidence_combination == "all":
            return self._evaluate_field_all(field_spec, evidence_specs)
        else:
            return self._evaluate_field_any(field_spec, evidence_specs)

    def _evaluate_field_all(
        self,
        field_spec: FieldSpec,
        evidence_specs: list[EvidenceSpec],
    ) -> FieldEvaluation:
        """Evaluate field with ALL combination logic."""
        all_matches: list[EvidenceMatch] = []
        all_satisfied = True
        any_missing = False
        any_uncertain = False

        for i, evidence_spec in enumerate(evidence_specs):
            matches = self._find_evidence_matches(evidence_spec)

            # Check if any matches are actually found (not "missing")
            has_valid_matches = any(m.outcome != "missing" for m in matches)

            if i == 0:
                if not has_valid_matches:
                    return FieldEvaluation(
                        field_id=field_spec.field_id,
                        label=field_spec.label,
                        outcome="missing",
                        reason=f"Anchor evidence ({evidence_spec.evidence_type}) not found.",
                        evidence_type=evidence_spec.evidence_type,
                    )

                # Check anchor matches for uncertain outcomes
                if any(m.outcome == "uncertain" for m in matches):
                    any_uncertain = True
                    all_satisfied = False

                # Add anchor matches to all_matches
                all_matches.extend(matches)
                anchor_matches = matches
            else:
                if not has_valid_matches:
                    any_missing = True
                    all_satisfied = False
                else:
                    local_matches = self._associate_with_anchor(anchor_matches, matches)
                    if not local_matches:
                        # Evidence exists in the document but is not locally
                        # associated with the anchor: ambiguous association.
                        any_uncertain = True
                        all_satisfied = False
                    else:
                        if any(m.outcome == "uncertain" for m in local_matches):
                            any_uncertain = True
                            all_satisfied = False
                        all_matches.extend(local_matches)

        if all_satisfied and not any_missing:
            return self._build_field_evaluation(
                field_spec,
                "satisfied",
                "All evidence specifications satisfied with local association.",
                evidence_specs[0].evidence_type,
                all_matches,
            )
        elif any_missing:
            return self._build_field_evaluation(
                field_spec,
                "missing",
                "One or more evidence specifications were not found in the document.",
                evidence_specs[0].evidence_type,
                all_matches,
            )
        else:
            return self._build_field_evaluation(
                field_spec,
                "uncertain",
                "Evidence was found but association with the anchor is ambiguous or uncertain.",
                evidence_specs[0].evidence_type,
                all_matches,
            )

    def _evaluate_field_any(
        self,
        field_spec: FieldSpec,
        evidence_specs: list[EvidenceSpec],
    ) -> FieldEvaluation:
        """Evaluate field with ANY combination logic."""
        all_matches: list[EvidenceMatch] = []
        any_satisfied = False
        any_uncertain = False

        for evidence_spec in evidence_specs:
            matches = self._find_evidence_matches(evidence_spec)
            all_matches.extend(matches)

            if any(m.outcome == "satisfied" for m in matches):
                any_satisfied = True
            elif any(m.outcome == "uncertain" for m in matches):
                any_uncertain = True

        if any_satisfied:
            return self._build_field_evaluation(
                field_spec,
                "satisfied",
                "At least one evidence specification satisfied.",
                evidence_specs[0].evidence_type if evidence_specs else None,
                all_matches,
            )
        elif any_uncertain:
            return self._build_field_evaluation(
                field_spec,
                "uncertain",
                "No evidence specification satisfied, but at least one uncertain.",
                evidence_specs[0].evidence_type if evidence_specs else None,
                all_matches,
            )
        else:
            return self._build_field_evaluation(
                field_spec,
                "missing",
                "All evidence specifications missing.",
                evidence_specs[0].evidence_type if evidence_specs else None,
                all_matches,
            )

    def _find_evidence_matches(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Find all matches for an evidence specification in the document."""
        matches: list[EvidenceMatch] = []

        try:
            if evidence_spec.evidence_type == "keyword":
                matches = self._match_keyword(evidence_spec)
            elif evidence_spec.evidence_type == "regex":
                matches = self._match_regex(evidence_spec)
            elif evidence_spec.evidence_type == "section_heading":
                matches = self._match_section_heading(evidence_spec)
            elif evidence_spec.evidence_type == "identifier":
                matches = self._match_identifier(evidence_spec)
            elif evidence_spec.evidence_type == "date":
                matches = self._match_date(evidence_spec)
            elif evidence_spec.evidence_type == "composite":
                return [
                    EvidenceMatch(
                        evidence_spec=evidence_spec,
                        matched_text="",
                        line_idx=-1,
                        line_offset=-1,
                        char_start=-1,
                        char_end=-1,
                        outcome="uncertain",
                        reason="Composite evidence type not implemented in Phase 2C.",
                    )
                ]
            else:
                return [
                    EvidenceMatch(
                        evidence_spec=evidence_spec,
                        matched_text="",
                        line_idx=-1,
                        line_offset=-1,
                        char_start=-1,
                        char_end=-1,
                        outcome="uncertain",
                        reason=f"Unsupported evidence type: {evidence_spec.evidence_type}",
                    )
                ]
        except re.error as exc:
            return [
                EvidenceMatch(
                    evidence_spec=evidence_spec,
                    matched_text="",
                    line_idx=-1,
                    line_offset=-1,
                    char_start=-1,
                    char_end=-1,
                    outcome="uncertain",
                    reason=f"Invalid regex pattern: {exc}",
                )
            ]

        return self._apply_extraction_expectation(matches, evidence_spec)

    def _match_keyword(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Match keywords in the document using word boundaries."""
        matches: list[EvidenceMatch] = []
        flags = 0 if evidence_spec.extraction_expectation.case_sensitive else re.IGNORECASE

        for pattern in evidence_spec.patterns:
            if pattern and pattern[0].isalnum() and pattern[-1].isalnum():
                regex = rf"\b{re.escape(pattern)}\b"
            else:
                regex = re.escape(pattern)
            for line_idx, (line_offset, line) in enumerate(self.lines):
                for match in re.finditer(regex, line, flags):
                    matches.append(
                        EvidenceMatch(
                            evidence_spec=evidence_spec,
                            matched_text=match.group(0),
                            line_idx=line_idx,
                            line_offset=line_offset,
                            char_start=line_offset + match.start(),
                            char_end=line_offset + match.end(),
                            outcome="satisfied",
                            reason=f"Keyword '{pattern}' found.",
                        )
                    )
        return matches

    def _match_regex(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Match regex patterns in the document."""
        matches: list[EvidenceMatch] = []
        flags = (
            0
            if evidence_spec.extraction_expectation.case_sensitive
            else re.IGNORECASE
        )

        for pattern in evidence_spec.patterns:
            compiled = re.compile(pattern, flags)
            for line_idx, (line_offset, line) in enumerate(self.lines):
                for match in compiled.finditer(line):
                    matches.append(
                        EvidenceMatch(
                            evidence_spec=evidence_spec,
                            matched_text=match.group(0),
                            line_idx=line_idx,
                            line_offset=line_offset,
                            char_start=line_offset + match.start(),
                            char_end=line_offset + match.end(),
                            outcome="satisfied",
                            reason=f"Regex pattern matched: '{pattern}'.",
                        )
                    )
        return matches

    def _match_section_heading(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Match section headings and their associated content."""
        matches: list[EvidenceMatch] = []
        flags = 0 if evidence_spec.extraction_expectation.case_sensitive else re.IGNORECASE

        for pattern in evidence_spec.patterns:
            compiled = re.compile(pattern, flags)
            for line_idx, (line_offset, line) in enumerate(self.lines):
                search_match = compiled.search(line)
                if not search_match:
                    continue

                stripped = line.strip()
                outcome = "satisfied"
                reason = f"Section heading matched: '{pattern}'."

                if evidence_spec.extraction_expectation.treat_ambiguous_as_uncertain:
                    # A heading-like line starts with the matched heading text
                    # and is short. A match buried mid-sentence in a long line
                    # is an ambiguous section signal.
                    heading_start = stripped.lower().find(search_match.group(0).lower()) <= 5
                    heading_like = heading_start and len(stripped) <= 60
                    if not heading_like:
                        outcome = "uncertain"
                        reason += " Match is not heading-like; treat_ambiguous_as_uncertain enabled."

                matches.append(
                    EvidenceMatch(
                        evidence_spec=evidence_spec,
                        matched_text=search_match.group(0),
                        line_idx=line_idx,
                        line_offset=line_offset,
                        char_start=line_offset + search_match.start(),
                        char_end=line_offset + search_match.end(),
                        outcome=outcome,
                        reason=reason,
                    )
                )
        return matches

    def _match_identifier(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Match identifier patterns with label/context association."""
        matches: list[EvidenceMatch] = []
        flags = 0 if evidence_spec.extraction_expectation.case_sensitive else re.IGNORECASE

        for pattern in evidence_spec.patterns:
            compiled = re.compile(pattern, flags)
            for line_idx, (line_offset, line) in enumerate(self.lines):
                for match in compiled.finditer(line):
                    outcome = "satisfied"
                    reason = f"Identifier pattern matched: '{pattern}'."

                    if evidence_spec.extraction_expectation.treat_ambiguous_as_uncertain:
                        outcome = "uncertain"
                        reason += " Ambiguous identifier; treat_ambiguous_as_uncertain enabled."

                    matches.append(
                        EvidenceMatch(
                            evidence_spec=evidence_spec,
                            matched_text=match.group(0),
                            line_idx=line_idx,
                            line_offset=line_offset,
                            char_start=line_offset + match.start(),
                            char_end=line_offset + match.end(),
                            outcome=outcome,
                            reason=reason,
                        )
                    )
        return matches

    def _match_date(self, evidence_spec: EvidenceSpec) -> list[EvidenceMatch]:
        """Match date patterns with label/context association."""
        matches: list[EvidenceMatch] = []
        flags = 0 if evidence_spec.extraction_expectation.case_sensitive else re.IGNORECASE

        for pattern in evidence_spec.patterns:
            compiled = re.compile(pattern, flags)
            for line_idx, (line_offset, line) in enumerate(self.lines):
                for match in compiled.finditer(line):
                    outcome = "satisfied"
                    reason = f"Date pattern matched: '{pattern}'."

                    if evidence_spec.extraction_expectation.treat_ambiguous_as_uncertain:
                        outcome = "uncertain"
                        reason += " Ambiguous date; treat_ambiguous_as_uncertain enabled."

                    matches.append(
                        EvidenceMatch(
                            evidence_spec=evidence_spec,
                            matched_text=match.group(0),
                            line_idx=line_idx,
                            line_offset=line_offset,
                            char_start=line_offset + match.start(),
                            char_end=line_offset + match.end(),
                            outcome=outcome,
                            reason=reason,
                        )
                    )
        return matches

    def _apply_extraction_expectation(
        self,
        matches: list[EvidenceMatch],
        evidence_spec: EvidenceSpec,
    ) -> list[EvidenceMatch]:
        """Apply extraction expectation rules to filter/refine matches."""
        exp = evidence_spec.extraction_expectation

        if not matches:
            return [
                EvidenceMatch(
                    evidence_spec=evidence_spec,
                    matched_text="",
                    line_idx=-1,
                    line_offset=-1,
                    char_start=-1,
                    char_end=-1,
                    outcome="missing",
                    reason="No matches found for evidence specification.",
                )
            ]

        valid_matches = [m for m in matches if m.outcome != "missing"]

        if len(valid_matches) < exp.min_matches:
            for m in valid_matches:
                m.outcome = "uncertain"
                m.reason += f" Insufficient matches ({len(valid_matches)}/{exp.min_matches})."
            return matches

        if exp.requires_adjacent_value:
            filtered = []
            for m in valid_matches:
                if self._has_adjacent_value(m):
                    filtered.append(m)
                else:
                    m.outcome = "uncertain"
                    m.reason += " Adjacent value required but not found."
            if not filtered:
                return [
                    EvidenceMatch(
                        evidence_spec=evidence_spec,
                        matched_text="",
                        line_idx=-1,
                        line_offset=-1,
                        char_start=-1,
                        char_end=-1,
                        outcome="uncertain",
                        reason="Matches found but none have required adjacent value.",
                    )
                ]
            return filtered

        return matches

    def _has_adjacent_value(self, match: EvidenceMatch) -> bool:
        """Check if match has a value on same line or next non-empty line."""
        line_idx = match.line_idx
        line_offset, line = self.lines[line_idx]

        remainder = line[match.char_end - line_offset :].strip()
        if remainder and not all(c in ".:;,-" for c in remainder):
            return True

        next_line = _find_next_non_empty_line(self.lines, line_idx)
        if next_line:
            _, next_line_text = next_line
            if next_line_text.strip():
                return True

        return False

    def _associate_with_anchor(
        self,
        anchor_matches: list[EvidenceMatch],
        other_matches: list[EvidenceMatch],
    ) -> list[EvidenceMatch]:
        """Associate other evidence matches with anchor matches locally."""
        associated: list[EvidenceMatch] = []

        for anchor in anchor_matches:
            if anchor.outcome != "satisfied":
                continue

            line_idx = anchor.line_idx
            line_offset, line = self.lines[line_idx]

            anchor_remainder = line[anchor.char_end - line_offset :].strip()
            # Check if remainder is empty or only punctuation
            remainder_is_empty_or_punct = not anchor_remainder or all(c in ".:;,-" for c in anchor_remainder)

            local_lines = []
            if not remainder_is_empty_or_punct:
                local_lines.append(anchor_remainder)

            next_line = _find_next_non_empty_line(self.lines, line_idx)
            has_own_label = False
            if next_line and remainder_is_empty_or_punct:
                next_line_idx, next_line_text = next_line
                next_line_stripped = next_line_text.strip()
                # Check if next line appears to have its own label (words followed by colon)
                # If so, don't use it for association to avoid cross-field contamination
                has_own_label = bool(re.match(r'^[A-Za-z][A-Za-z\s]{1,30}:', next_line_stripped))
                if not has_own_label:
                    local_lines.append(next_line_stripped)

            local_context = " ".join(local_lines)

            for other in other_matches:
                if other.line_idx == line_idx or (next_line and other.line_idx == next_line[0] and not has_own_label):
                    if other.matched_text.lower() in local_context.lower():
                        associated.append(other)
                        break

        return associated

    def _build_field_evaluation(
        self,
        field_spec: FieldSpec,
        outcome: FieldOutcome,
        reason: str,
        evidence_type: EvidenceType | None,
        matches: list[EvidenceMatch],
    ) -> FieldEvaluation:
        """Build a FieldEvaluation from matches."""
        snippets = []
        locations = []

        for m in matches[:MAX_SNIPPETS_PER_FIELD]:
            if m.matched_text:
                snippets.append(_clean_snippet(m.matched_text))
                locations.append({
                    "line_idx": m.line_idx,
                    "char_start": m.char_start,
                    "char_end": m.char_end,
                })

        return FieldEvaluation(
            field_id=field_spec.field_id,
            label=field_spec.label,
            outcome=outcome,
            reason=reason,
            evidence_type=evidence_type,
            evidence_snippets=snippets,
            match_locations=locations,
        )

    def _evaluate_alternative_group(
        self,
        group,
    ) -> AlternativeGroupEvaluation:
        """Evaluate an alternative group."""
        option_evaluations: list[FieldEvaluation] = []
        satisfied_count = 0
        uncertain_count = 0

        for option in group.options:
            eval_result = self._evaluate_field(option)
            option_evaluations.append(eval_result)

            if eval_result.outcome == "satisfied":
                satisfied_count += 1
            elif eval_result.outcome == "uncertain":
                uncertain_count += 1

        min_required = group.min_required

        if satisfied_count >= min_required:
            outcome: FieldOutcome = "satisfied"
            reason = f"Group satisfied: {satisfied_count}/{min_required} options met."
        elif satisfied_count + uncertain_count >= min_required:
            outcome = "uncertain"
            reason = (
                f"Group uncertain: {satisfied_count} satisfied, {uncertain_count} uncertain; "
                f"minimum {min_required} could be met."
            )
        else:
            outcome = "missing"
            reason = (
                f"Group missing: only {satisfied_count} satisfied, {uncertain_count} uncertain; "
                f"cannot meet minimum {min_required}."
            )

        return AlternativeGroupEvaluation(
            group_id=group.group_id,
            label=group.label,
            outcome=outcome,
            reason=reason,
            satisfied_count=satisfied_count,
            uncertain_count=uncertain_count,
            option_evaluations=option_evaluations,
        )

    def _evaluate_conditional_rule(self, rule: ConditionalRule) -> ConditionalRuleEvaluation:
        """Evaluate a conditional rule."""
        trigger = rule.trigger
        trigger_outcome: EvidenceOutcome = "missing"
        trigger_reason = ""

        if trigger.trigger_type == "field_present":
            target_id = trigger.target
            field_eval = self.independent_field_results.get(target_id)
            if field_eval is None:
                trigger_outcome = "missing"
                trigger_reason = f"Referenced field '{target_id}' not found in independent evaluations."
            elif field_eval.outcome == "satisfied":
                trigger_outcome = "satisfied"
                trigger_reason = f"Referenced field '{target_id}' is satisfied."
            elif field_eval.outcome == "missing":
                trigger_outcome = "missing"
                trigger_reason = f"Referenced field '{target_id}' is missing."
            else:
                trigger_outcome = "uncertain"
                trigger_reason = f"Referenced field '{target_id}' is uncertain."

        elif trigger.trigger_type == "keyword_present":
            pattern = trigger.target
            flags = re.IGNORECASE
            try:
                compiled = re.compile(pattern, flags)
                found = any(compiled.search(line[1]) for line in self.lines)
                if found:
                    trigger_outcome = "satisfied"
                    trigger_reason = f"Keyword pattern '{pattern}' found in document."
                else:
                    trigger_outcome = "missing"
                    trigger_reason = f"Keyword pattern '{pattern}' not found in document."
            except re.error as exc:
                trigger_outcome = "uncertain"
                trigger_reason = f"Invalid regex in keyword_present trigger: {exc}"

        elif trigger.trigger_type == "extension_in":
            trigger_outcome = "uncertain"
            trigger_reason = "extension_in trigger requires document extension context (not available in pure evaluator)."

        field_evaluations: list[FieldEvaluation] = []

        if trigger_outcome == "satisfied":
            for field_spec in rule.then_require_fields:
                eval_result = self._evaluate_field(field_spec)
                field_evaluations.append(eval_result)
        elif trigger_outcome == "missing":
            for field_spec in rule.then_require_fields:
                field_evaluations.append(
                    FieldEvaluation(
                        field_id=field_spec.field_id,
                        label=field_spec.label,
                        outcome="not_applicable",
                        reason=f"Conditional rule '{rule.rule_id}' trigger not satisfied.",
                    )
                )
        else:
            for field_spec in rule.then_require_fields:
                field_evaluations.append(
                    FieldEvaluation(
                        field_id=field_spec.field_id,
                        label=field_spec.label,
                        outcome="uncertain",
                        reason=f"Conditional rule '{rule.rule_id}' trigger uncertain.",
                    )
                )

        return ConditionalRuleEvaluation(
            rule_id=rule.rule_id,
            description=rule.description,
            trigger_outcome=trigger_outcome,
            trigger_reason=trigger_reason,
            field_evaluations=field_evaluations,
        )

    def _determine_overall_decision(self, result: RequirementEvaluationResult) -> None:
        """Determine the overall evaluation decision using conservative logic."""
        mandatory_satisfied = True
        mandatory_uncertain = False
        mandatory_missing = False

        for fe in result.field_evaluations:
            field_spec = self._find_field_spec(fe.field_id)
            if field_spec is None:
                continue

            is_mandatory = any(f.field_id == fe.field_id for f in self.schema.mandatory_fields)
            is_conditional = any(
                fe.field_id in [f.field_id for f in r.then_require_fields]
                for r in self.schema.conditional_rules
            )

            if is_mandatory and not is_conditional:
                if fe.outcome == "missing":
                    mandatory_missing = True
                    mandatory_satisfied = False
                elif fe.outcome == "uncertain":
                    mandatory_uncertain = True
                    mandatory_satisfied = False

        for age in result.alternative_group_evaluations:
            if age.outcome == "missing":
                mandatory_missing = True
                mandatory_satisfied = False
            elif age.outcome == "uncertain":
                mandatory_uncertain = True
                mandatory_satisfied = False

        for cre in result.conditional_rule_evaluations:
            for fe in cre.field_evaluations:
                if fe.outcome == "missing":
                    mandatory_missing = True
                    mandatory_satisfied = False
                elif fe.outcome == "uncertain":
                    mandatory_uncertain = True
                    mandatory_satisfied = False

        if mandatory_missing:
            result.overall_decision = "needs_review"
            result.overall_reason = "One or more mandatory requirements are missing."
        elif mandatory_uncertain:
            result.overall_decision = "needs_review"
            result.overall_reason = "One or more mandatory requirements are uncertain."
        elif mandatory_satisfied:
            result.overall_decision = "matched"
            result.overall_reason = "All mandatory requirements satisfied."
        else:
            result.overall_decision = "needs_review"
            result.overall_reason = "Unable to determine mandatory requirement status."

    def _find_field_spec(self, field_id: str) -> FieldSpec | None:
        """Find a FieldSpec by field_id in the schema."""
        for f in self.schema.mandatory_fields:
            if f.field_id == field_id:
                return f
        for f in self.schema.optional_fields:
            if f.field_id == field_id:
                return f
        for g in self.schema.alternative_groups:
            for f in g.options:
                if f.field_id == field_id:
                    return f
        for r in self.schema.conditional_rules:
            for f in r.then_require_fields:
                if f.field_id == field_id:
                    return f
        return None


def evaluate_requirements(
    schema: CategoryRequirementSchema,
    document_text: str,
) -> RequirementEvaluationResult:
    """
    Convenience function to evaluate requirements.

    Args:
        schema: The active category requirement schema.
        document_text: Extracted document text.

    Returns:
        RequirementEvaluationResult with detailed evaluations.
    """
    evaluator = RequirementEvaluator(schema, document_text)
    return evaluator.evaluate()