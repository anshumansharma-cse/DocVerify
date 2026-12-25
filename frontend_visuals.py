"""Presentation helpers for persisted visual validation evidence."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any


def ranked_visual_candidates(visual_validation: Any) -> list[dict[str, Any]]:
    """Return valid visual candidates in descending score order."""
    if not isinstance(visual_validation, dict):
        return []

    matches = visual_validation.get("visual_matches")
    if not isinstance(matches, list):
        return []

    candidates = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        name = match.get("requirement_name")
        score = match.get("similarity")
        if (
            not isinstance(name, str)
            or not name.strip()
            or isinstance(score, bool)
            or not isinstance(score, Real)
            or not math.isfinite(score)
        ):
            continue
        candidates.append({
            "requirement_name": name.strip(),
            "similarity": score,
        })

    return sorted(candidates, key=lambda candidate: candidate["similarity"], reverse=True)
