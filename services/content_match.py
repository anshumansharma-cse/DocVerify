"""
Evidence-based hybrid content classification for DocVerify.

Classification combines:
1. Deterministic text cues.
2. Semantic similarity using the cached sentence-transformer model.
3. Negation-aware cue detection.
4. Category-specific strong-evidence handling.

Important:
- Semantic similarity alone never confirms a document.
- Identity Proof is a unified category for all identity cards/documents.
- Strong identity evidence can overcome weak semantic similarity.
- Weak or contradictory evidence still produces needs_review.
"""

import re
from functools import lru_cache

from sentence_transformers import util

from services.content_categories import CONTENT_CATEGORIES
from services.semantic_match import get_model


CONTENT_SIMILARITY_THRESHOLD = 0.35
CONTENT_AMBIGUITY_MARGIN = 0.05
DEFAULT_MAX_CONTENT_CHARS = 4000

# Negation phrases that invalidate nearby cue matches.
NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|without|lacking|absent|neither|never|"
    r"does\s+not|do\s+not|is\s+not|are\s+not)\b",
    re.IGNORECASE,
)

# A 12-digit number, optionally separated into Aadhaar-style groups.
# This is supporting evidence only; it does not verify an Aadhaar number.
NUMERIC_ID_PATTERN = re.compile(
    r"(?<!\d)(?:\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)"
)


def normalize_content_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> str:
    """Normalize whitespace and retain representative beginning/end text."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()

    if len(cleaned) <= max_chars:
        return cleaned

    head_len = max_chars // 2
    tail_len = max_chars - head_len

    return f"{cleaned[:head_len]} {cleaned[-tail_len:]}"


def _is_negated(text: str, match_start: int) -> bool:
    """
    Determine whether a cue occurrence is negated.

    The check is limited to the current clause so that a negative statement
    elsewhere in the document does not invalidate unrelated evidence.

    Examples:
        "No employer details are provided" -> negated
        "Designation: Junior Engineer" -> positive
        "The employee works at SRM" -> positive
    """
    prefix = text[max(0, match_start - 90):match_start]

    # Only inspect text after the most recent clause boundary.
    clause_parts = re.split(r"[.!?;\n]", prefix)
    current_clause = clause_parts[-1] if clause_parts else prefix

    return bool(NEGATION_PATTERN.search(current_clause))


def _find_positive_pattern(
    text: str,
    pattern: str,
) -> bool:
    """Return True when a pattern has at least one non-negated occurrence."""
    try:
        matches = re.finditer(pattern, text, flags=re.IGNORECASE)
    except re.error:
        return False

    for match in matches:
        if not _is_negated(text, match.start()):
            return True

    return False


def _identity_numeric_identifier_present(text: str) -> bool:
    """Detect a possible 12-digit identity number as supporting evidence."""
    return bool(NUMERIC_ID_PATTERN.search(text or ""))


def score_content_cues(
    text: str,
    category_names: tuple[str, ...] | list[str],
) -> dict[str, dict]:
    """
    Evaluate deterministic evidence for each configured category.

    The returned structure is intentionally compatible with the existing
    test suite and validation service.
    """
    scores: dict[str, dict] = {}

    source_text = text or ""

    for category in category_names:
        spec = CONTENT_CATEGORIES.get(category)

        if not spec:
            scores[category] = {
                "configured": False,
                "matched_cues": [],
                "cue_count": 0,
                "min_cues": 0,
                "cues_satisfied": False,
            }
            continue

        matched: list[str] = []

        for label, pattern in spec.get("cue_patterns", []):
            if _find_positive_pattern(source_text, pattern):
                matched.append(label)

        # Aadhaar-style 12-digit number is supporting evidence.
        # Do not add this cue to other document categories.
        if (
            category == "Identity Proof"
            and _identity_numeric_identifier_present(source_text)
        ):
            matched.append("numeric_identity_identifier")

        min_cues = int(spec.get("min_cues", 1))

        scores[category] = {
            "configured": True,
            "matched_cues": matched,
            "cue_count": len(matched),
            "min_cues": min_cues,
            "cues_satisfied": len(matched) >= min_cues,
        }

    return scores


@lru_cache(maxsize=32)
def get_content_category_embeddings(category_names: tuple[str, ...]):
    """Generate and cache category prototype embeddings."""
    model = get_model()

    category_data = []

    for category in category_names:
        spec = CONTENT_CATEGORIES.get(category)

        descriptions = (
            spec["descriptions"]
            if spec and spec.get("descriptions")
            else [category]
        )

        category_data.append({
            "name": category,
            "descriptions": descriptions,
        })

    all_descriptions = [
        description
        for item in category_data
        for description in item["descriptions"]
    ]

    embeddings = model.encode(
        all_descriptions,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    return category_data, embeddings


def _inconclusive_result(
    reason: str,
    suggested_type: str | None = None,
    similarity: float | None = None,
    margin: float | None = None,
    matched_cues: list[str] | None = None,
    matches: list[dict] | None = None,
) -> dict:
    """Build a consistent needs_review response."""
    return {
        "content_detected_type": None,
        "content_suggested_type": suggested_type,
        "content_method": "content_hybrid",
        "content_similarity": similarity,
        "ambiguity_margin": margin,
        "matched_cues": matched_cues or [],
        "matches": matches or [],
        "decision_hint": "needs_review",
        "reason": reason,
    }


def _is_strong_identity_evidence(cue_info: dict) -> bool:
    """
    Identity Proof can be confirmed by strong independent ID evidence.

    This allows real identity cards to be identified even when OCR is noisy
    and semantic similarity is slightly below the general threshold.

    The global semantic threshold is not changed.
    """
    spec = CONTENT_CATEGORIES.get("Identity Proof", {})

    required = int(spec.get("strong_evidence_min_cues", 3))

    return (
        cue_info.get("configured", False)
        and cue_info.get("cue_count", 0) >= required
    )


def _has_strong_category_cues(category: str, cue_info: dict) -> bool:
    """Return whether a category's explicitly configured strong cues exist."""
    required = CONTENT_CATEGORIES.get(category, {}).get("strong_evidence_cues", ())
    matched = set(cue_info.get("matched_cues", ()))
    return bool(required) and set(required).issubset(matched)


def classify_document_content(
    text: str,
    requirement_names: list[str],
) -> dict:
    """
    Identify a document category using deterministic and semantic evidence.

    Normal confirmation requires:
    - Configured category.
    - Minimum deterministic cues.
    - Semantic similarity >= CONTENT_SIMILARITY_THRESHOLD.
    - No unresolved ambiguity with another cue-qualified category.

    Identity Proof has an additional category-specific path:
    - Three or more independent identity cues can compensate for low
      semantic similarity caused by noisy OCR.

    Experience certificates can use their configured title plus role cue pair
    as strong content evidence, subject to the same competing-category check.

    Semantic similarity alone never confirms a category.
    """
    normalized_text = normalize_content_text(text)

    if not normalized_text:
        return _inconclusive_result(
            "Extracted document text is empty."
        )

    categories = tuple(dict.fromkeys(
        name.strip()
        for name in requirement_names
        if isinstance(name, str) and name.strip()
    ))

    if not categories:
        return _inconclusive_result(
            "No document categories are configured."
        )

    cue_scores = score_content_cues(text, categories)

    model = get_model()

    category_data, description_embeddings = (
        get_content_category_embeddings(categories)
    )

    content_embedding = model.encode(
        normalized_text,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    similarities = util.cos_sim(
        content_embedding,
        description_embeddings,
    )[0]

    ranked: list[dict] = []
    position = 0

    for item in category_data:
        category = item["name"]
        description_count = len(item["descriptions"])

        category_similarities = similarities[
            position:position + description_count
        ]

        best_similarity = round(
            float(category_similarities.max().item()),
            4,
        )

        cue_info = cue_scores[category]

        ranked.append({
            "category": category,
            "similarity": best_similarity,
            "cue_count": cue_info["cue_count"],
            "min_cues": cue_info["min_cues"],
            "cues_satisfied": cue_info["cues_satisfied"],
            "configured": cue_info["configured"],
        })

        position += description_count

    # Categories with sufficient deterministic evidence rank first.
    ranked.sort(
        key=lambda row: (
            row["cues_satisfied"],
            row["similarity"],
        ),
        reverse=True,
    )

    top = ranked[0]

    top_category = top["category"]
    top_similarity = top["similarity"]
    top_cues = cue_scores[top_category]

    # Only cue-qualified categories compete for the ambiguity margin.
    eligible_competitors = [
        row
        for row in ranked[1:]
        if row["cues_satisfied"]
    ]

    if eligible_competitors:
        second_similarity = max(
            row["similarity"]
            for row in eligible_competitors
        )

        margin = round(
            top_similarity - second_similarity,
            4,
        )
    else:
        all_other_similarities = [
            row["similarity"]
            for row in ranked[1:]
        ]

        margin = (
            round(
                top_similarity - max(all_other_similarities),
                4,
            )
            if all_other_similarities
            else None
        )

    if not top_cues["configured"]:
        return _inconclusive_result(
            reason=(
                f"No content identification rules are configured "
                f"for {top_category}."
            ),
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matches=ranked[:3],
        )

    if not top_cues["cues_satisfied"]:
        return _inconclusive_result(
            reason=(
                "Content lacked sufficient deterministic category cues "
                "to confirm document identity."
            ),
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
        )

    # Category-specific strong evidence paths.
    strong_identity_evidence = (
        top_category == "Identity Proof"
        and _is_strong_identity_evidence(top_cues)
    )
    strong_category_cues = _has_strong_category_cues(top_category, top_cues)

    if (
        top_similarity < CONTENT_SIMILARITY_THRESHOLD
        and not strong_identity_evidence
        and not strong_category_cues
    ):
        return _inconclusive_result(
            reason=(
                "Content semantic similarity is below the required threshold."
            ),
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
        )

    # Strong evidence must not silently override a second independently
    # cue-qualified category.
    if (
        eligible_competitors
        and margin is not None
        and margin < CONTENT_AMBIGUITY_MARGIN
    ):
        return _inconclusive_result(
            reason=(
                "Multiple document categories have similar content "
                "similarity scores and sufficient deterministic cues."
            ),
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
        )

    if strong_identity_evidence:
        confirmation_reason = (
            "Content identified as Identity Proof using strong identity "
            "document evidence."
        )
    elif strong_category_cues:
        confirmation_reason = (
            f"Content identified as {top_category} using its configured "
            "strong title and role cues."
        )
    else:
        confirmation_reason = (
            f"Content identified as {top_category} using hybrid "
            "deterministic cues and semantic similarity."
        )

    return {
        "content_detected_type": top_category,
        "content_suggested_type": top_category,
        "content_method": "content_hybrid",
        "content_similarity": top_similarity,
        "ambiguity_margin": margin,
        "matched_cues": top_cues["matched_cues"],
        "matches": ranked[:3],
        "decision_hint": "matched",
        "reason": confirmation_reason,
    }
