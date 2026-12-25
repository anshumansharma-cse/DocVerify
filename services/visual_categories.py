"""Visual-only candidate selection from database-backed requirements."""

from __future__ import annotations

from collections.abc import Iterable

from models import Requirement
from services.requirement_routing import requirement_routing


def get_visual_category_names(requirements: Iterable[Requirement]) -> list[str]:
    """Return requirements whose valid extension allowlist is image-only."""
    return [
        requirement.name
        for requirement in requirements
        if requirement.name
        and requirement_routing(requirement).route == "visual_only"
    ]
