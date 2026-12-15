"""
Content-based document identification for DocVerify (Phase 2A).

Uses a local hybrid approach:
1. Declarative provisional cue patterns from `services/content_categories.py`.
2. Semantic similarity on extracted document text using `all-MiniLM-L6-v2`
   (reusing the cached model loader from `services/semantic_match.py`).

Semantic similarity alone never establishes document identity.
"""

import re
from functools import lru_cache

from sentence_transformers import util

from services.content_categories import CONTENT_CATEGORIES
from services.semantic_match import get_model

CONTENT_SIMILARITY_THRESHOLD = 0.35
CONTENT_AMBIGUITY_MARGIN = 0.05
DEFAULT_MAX_CONTENT_CHARS = 4000


def normalize_content_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> str:
    """Normalize whitespace and sample representative text for embedding."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned

    head_len = max_chars // 2
    tail_len = max_chars - head_len
    return f"{cleaned[:head_len]} {cleaned[-tail_len:]}"


def score_content_cues(
    text: str,
    category_names: tuple[str, ...],
) -> dict[str, dict]:
    """Evaluate declarative cue patterns for each configured category."""
    scores: dict[str, dict] = {}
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
            if re.search(pattern, text, flags=re.IGNORECASE):
                matched.append(label)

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
    """Generate and cache content prototype embeddings for configured categories."""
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
        desc
        for item in category_data
        for desc in item["descriptions"]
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
    """Return a consistent inconclusive content-identification result."""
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


def classify_document_content(
    text: str,
    requirement_names: list[str],
) -> dict:
    """
    Identify the likely document category from extracted text only.

    A category is confirmed (`content_detected_type`) only when:
    1. It is configured in `CONTENT_CATEGORIES`.
    2. Its deterministic cue patterns meet `min_cues`.
    3. Its embedding similarity clears `CONTENT_SIMILARITY_THRESHOLD`
       and leads the runner-up by at least `CONTENT_AMBIGUITY_MARGIN`.
    """
    normalized_text = normalize_content_text(text)
    if not normalized_text:
        return _inconclusive_result("Extracted document text is empty.")

    categories = tuple(dict.fromkeys(
        name.strip()
        for name in requirement_names
        if isinstance(name, str) and name.strip()
    ))
    if not categories:
        return _inconclusive_result("No document categories are configured.")

    cue_scores = score_content_cues(text, categories)

    model = get_model()
    category_data, description_embeddings = get_content_category_embeddings(categories)
    content_embedding = model.encode(
        normalized_text,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    similarities = util.cos_sim(content_embedding, description_embeddings)[0]

    ranked: list[dict] = []
    position = 0
    for item in category_data:
        count = len(item["descriptions"])
        cat_scores = similarities[position:position + count]
        best_sim = round(float(cat_scores.max().item()), 4)
        cue_info = cue_scores[item["name"]]
        ranked.append({
            "category": item["name"],
            "similarity": best_sim,
            "cue_count": cue_info["cue_count"],
            "min_cues": cue_info["min_cues"],
            "cues_satisfied": cue_info["cues_satisfied"],
            "configured": cue_info["configured"],
        })
        position += count

    ranked.sort(
        key=lambda row: (row["cues_satisfied"], row["similarity"]),
        reverse=True,
    )

    top = ranked[0]
    top_category = top["category"]
    top_similarity = top["similarity"]
    top_cues = cue_scores[top_category]

    eligible_competitors = [
        row["similarity"]
        for row in ranked[1:]
        if row["cues_satisfied"]
    ]
    if eligible_competitors:
        second_similarity = max(eligible_competitors)
        margin: float | None = round(top_similarity - second_similarity, 4)
    else:
        all_others = [row["similarity"] for row in ranked[1:]]
        margin = (
            round(top_similarity - max(all_others), 4)
            if (not top_cues["cues_satisfied"] and all_others)
            else None
        )

    if not top_cues["configured"]:
        return _inconclusive_result(
            f"No content identification rules are configured for {top_category}.",
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=[],
            matches=ranked[:3],
        )

    if not top_cues["cues_satisfied"]:
        return _inconclusive_result(
            "Content lacked sufficient deterministic category cues "
            "to confirm document identity.",
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
        )

    if top_similarity < CONTENT_SIMILARITY_THRESHOLD:
        return _inconclusive_result(
            "Content semantic similarity is below the required threshold.",
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
        )

    if eligible_competitors and margin is not None and margin < CONTENT_AMBIGUITY_MARGIN:
        return _inconclusive_result(
            "Multiple document categories have similar content similarity scores.",
            suggested_type=top_category,
            similarity=top_similarity,
            margin=margin,
            matched_cues=top_cues["matched_cues"],
            matches=ranked[:3],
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
        "reason": f"Content identified as {top_category} using hybrid cues and similarity.",
    }
