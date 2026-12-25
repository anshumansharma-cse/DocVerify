"""Validated interpretation of Requirements.allowed_extensions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from models import Requirement


SUPPORTED_UPLOAD_EXTENSIONS = frozenset(
    {".pdf", ".docx", ".doc", ".jpg", ".jpeg", ".png"}
)
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
DOCUMENT_EXTENSIONS = SUPPORTED_UPLOAD_EXTENSIONS - IMAGE_EXTENSIONS
_EXTENSION_PATTERN = re.compile(r"\.[a-z0-9][a-z0-9._+-]*\Z")

ValidationRoute = Literal["document", "visual_only", "unresolved"]


@dataclass(frozen=True)
class RequirementRouting:
    extensions: tuple[str, ...]
    valid: bool
    route: ValidationRoute
    error: str | None = None

    def allows(self, extension: str) -> bool:
        return self.valid and normalize_extension(extension) in self.extensions


def normalize_extension(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    extension = value.casefold().strip()
    if not extension:
        return ""
    return extension if extension.startswith(".") else f".{extension}"


def interpret_allowed_extensions(value: str | None) -> RequirementRouting:
    """Parse one database allowlist; reject the whole list on any bad entry."""
    try:
        entries = json.loads(value or "[]")
    except (json.JSONDecodeError, TypeError):
        return RequirementRouting((), False, "unresolved", "malformed_json")

    if not isinstance(entries, list) or not entries:
        return RequirementRouting((), False, "unresolved", "empty_or_not_list")

    normalized: list[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            return RequirementRouting((), False, "unresolved", "non_string_extension")
        extension = normalize_extension(entry)
        if (
            not _EXTENSION_PATTERN.fullmatch(extension)
            or extension not in SUPPORTED_UPLOAD_EXTENSIONS
        ):
            return RequirementRouting((), False, "unresolved", "unsupported_extension")
        normalized.append(extension)

    extensions = tuple(dict.fromkeys(normalized))
    route: ValidationRoute = (
        "document"
        if any(extension in DOCUMENT_EXTENSIONS for extension in extensions)
        else "visual_only"
    )
    return RequirementRouting(extensions, True, route)


def requirement_routing(requirement: Requirement) -> RequirementRouting:
    return interpret_allowed_extensions(requirement.allowed_extensions)


def globally_allowed_extensions(requirements: list[Requirement]) -> set[str]:
    """Return the configured union without confusing it with target policy."""
    return {
        extension
        for requirement in requirements
        for extension in requirement_routing(requirement).extensions
    }


def is_visual_only_requirement(requirement: Requirement) -> bool:
    return requirement_routing(requirement).route == "visual_only"


def supported_upload_extension(filename: str) -> str:
    return normalize_extension(Path(filename).suffix)
