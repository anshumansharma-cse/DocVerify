"""
Declarative Requirement Schema Registry for DocVerify (Phase 2B).

IMPORTANT:
- All schemas currently defined here are `[ILLUSTRATIVE DRAFT — NOT PRODUCTION POLICY]`.
- Their `schema_status` is `"draft"`, so they are NOT eligible for Phase 2C
  automated requirement evaluation until explicitly replaced/approved and set to `"active"`.
"""

from services.requirement_schema import CategoryRequirementSchema

# [ILLUSTRATIVE DRAFT — NOT PRODUCTION POLICY]
_RAW_SCHEMAS: list[dict] = [
    {
        "category": "Resume",
        "schema_version": "0.1.0-illustrative",
        "schema_status": "draft",
        "description": "Illustrative draft schema for Resume (not production policy).",
        "mandatory_fields": [
            {
                "field_id": "education_history",
                "label": "Education History",
                "description": "Academic qualifications or degree details.",
                "aliases": ["education", "academic qualifications", "qualification"],
                "evidence": {
                    "evidence_type": "section_heading",
                    "patterns": [r"\b(education|academic\s+qualifications?)\b"],
                    "extraction_expectation": {
                        "min_matches": 1,
                        "treat_ambiguous_as_uncertain": True,
                    },
                },
            }
        ],
        "alternative_groups": [
            {
                "group_id": "contact_channel",
                "label": "Candidate Contact Information",
                "description": "At least one reachable contact method.",
                "min_required": 1,
                "options": [
                    {
                        "field_id": "email_address",
                        "label": "Email Address",
                        "description": "Candidate email address.",
                        "aliases": ["email", "e-mail", "mail"],
                        "evidence": {
                            "evidence_type": "regex",
                            "patterns": [
                                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
                            ],
                        },
                    },
                    {
                        "field_id": "phone_number",
                        "label": "Phone Number",
                        "description": "Candidate contact number.",
                        "aliases": ["phone", "mobile", "contact no"],
                        "evidence": {
                            "evidence_type": "regex",
                            "patterns": [r"\b\+?\d[\d\s\-]{8,14}\d\b"],
                        },
                    },
                ],
            }
        ],
        "optional_fields": [
            {
                "field_id": "projects_section",
                "label": "Projects",
                "description": "Optional project portfolio.",
                "aliases": ["projects", "key projects"],
                "evidence": {
                    "evidence_type": "section_heading",
                    "patterns": [r"\b(projects|key\s+projects)\b"],
                },
            }
        ],
        "conditional_rules": [
            {
                "rule_id": "experience_tenure_rule",
                "description": "Illustrative conditional rule when experience section appears.",
                "trigger": {
                    "trigger_type": "keyword_present",
                    "target": r"\b(work\s+experience|employment\s+history)\b",
                },
                "then_require_fields": [
                    {
                        "field_id": "employment_tenure_or_role",
                        "label": "Employment Period or Role",
                        "description": "Role title or date indicator.",
                        "aliases": ["duration", "designation", "role"],
                        "evidence": {
                            "evidence_type": "keyword",
                            "patterns": ["duration", "present", "intern", "engineer"],
                        },
                    }
                ],
            }
        ],
    },
    {
        "category": "NOC",
        "schema_version": "0.1.0-illustrative",
        "schema_status": "draft",
        "description": "Illustrative draft schema for NOC (not production policy).",
        "mandatory_fields": [
            {
                "field_id": "no_objection_statement",
                "label": "No Objection Statement",
                "description": "Explicit statement granting permission / no objection.",
                "aliases": ["no objection", "noc", "no objection certificate"],
                "evidence": {
                    "evidence_type": "regex",
                    "patterns": [r"\b(no\s+objection(?:\s+certificate)?|noc)\b"],
                },
            }
        ],
        "optional_fields": [
            {
                "field_id": "issuing_authority",
                "label": "Issuing Authority",
                "description": "Organisation, institution, or signatory.",
                "aliases": ["principal", "dean", "registrar", "hr", "head of department"],
                "evidence": {
                    "evidence_type": "keyword",
                    "patterns": ["principal", "dean", "registrar", "hr"],
                },
            }
        ],
        "alternative_groups": [],
        "conditional_rules": [],
    },
]


def build_schema_registry(
    raw_schemas: list[dict] | None = None,
) -> dict[str, CategoryRequirementSchema]:
    """Validate and index schemas by casefolded category name."""
    source = _RAW_SCHEMAS if raw_schemas is None else raw_schemas
    registry: dict[str, CategoryRequirementSchema] = {}
    for raw in source:
        schema = CategoryRequirementSchema.model_validate(raw)
        key = schema.category.casefold()
        if key in registry:
            raise ValueError(
                f"Duplicate schema definition for category '{schema.category}'."
            )
        registry[key] = schema
    return registry


REQUIREMENT_REGISTRY: dict[str, CategoryRequirementSchema] = build_schema_registry()


def get_requirement_schema(
    category_name: str,
    *,
    active_only: bool = False,
    registry: dict[str, CategoryRequirementSchema] | None = None,
) -> CategoryRequirementSchema | None:
    """
    Look up a requirement schema by category name (case-insensitive).

    Returns None for unknown categories, or when `active_only=True` and the
    schema status is `draft` or `disabled`.
    """
    if not isinstance(category_name, str) or not category_name.strip():
        return None

    target_registry = REQUIREMENT_REGISTRY if registry is None else registry
    schema = target_registry.get(category_name.strip().casefold())
    if schema is None:
        return None

    if active_only and not schema.is_evaluation_eligible:
        return None

    return schema


def get_schema_lookup_status(
    category_name: str,
    registry: dict[str, CategoryRequirementSchema] | None = None,
) -> dict:
    """Return structured schema lookup and eligibility metadata for downstream stages."""
    schema = get_requirement_schema(category_name, active_only=False, registry=registry)
    if schema is None:
        return {
            "found": False,
            "eligible_for_evaluation": False,
            "schema_status": None,
            "canonical_category": None,
            "schema_version": None,
            "reason": f"No requirement schema is configured for '{category_name}'.",
        }

    if schema.schema_status == "draft":
        reason = (
            f"Requirement schema for '{schema.category}' is in draft status "
            "and not eligible for automated evaluation."
        )
    elif schema.schema_status == "disabled":
        reason = (
            f"Requirement schema for '{schema.category}' is disabled "
            "and not eligible for automated evaluation."
        )
    else:
        reason = f"Active requirement schema loaded for '{schema.category}'."

    return {
        "found": True,
        "eligible_for_evaluation": schema.is_evaluation_eligible,
        "schema_status": schema.schema_status,
        "canonical_category": schema.category,
        "schema_version": schema.schema_version,
        "reason": reason,
    }


def list_requirement_schemas(
    status: str | None = None,
    registry: dict[str, CategoryRequirementSchema] | None = None,
) -> list[CategoryRequirementSchema]:
    """List registered schemas, optionally filtered by `schema_status`."""
    target_registry = REQUIREMENT_REGISTRY if registry is None else registry
    schemas = list(target_registry.values())
    if status is not None:
        schemas = [s for s in schemas if s.schema_status == status]
    return schemas
