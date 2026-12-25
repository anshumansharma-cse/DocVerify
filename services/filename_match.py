
import re
from pathlib import Path


# Explicit filename aliases. These are rule-based, not semantic matches.
FILENAME_ALIASES = {
    "Bottle": [
        "my bottle",
    ],
    "Resume": [
        "resume",
        "cv",
        "curriculum vitae",
        "biodata",
        "bio data",
    ],
    "NOC": [
        "noc",
        "no objection certificate",
        "no objection",
    ],
    "Academic Transcript": [
        "academic transcript",
        "college transcript",
        "transcript",
        "academic record",
    ],
    "Marksheet": [
        "marksheet",
        "mark sheet",
        "grade sheet",
    ],
    "Degree / Provisional Certificate": [
        "degree certificate",
        "provisional certificate",
        "degree",
    ],
    "Identity Proof": [
        "identity proof",
        "id proof",
        "id",
        "identity",
        "aadhaar",
        "aadhar",
        "pan card",
        "passport",
        "voter id",
    ],
    "Experience / Internship Certificate": [
        "experience certificate",
        "internship certificate",
        "employment certificate",
        "experience",
        "internship",
    ],
}


def normalize_filename(filename: str) -> str:
    """
    Normalise filenames while supporting:
    - Spaces
    - Underscores and hyphens
    - CamelCase
    - Attached prefixes/suffixes
    """

    stem = Path(filename).stem

    # Split CamelCase: MyResume -> My Resume
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)

    # Split acronym-to-word transitions: NOCReport -> NOC Report
    stem = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", stem)

    # Split letters and digits
    stem = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", stem)
    stem = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", stem)

    # Remove punctuation and standardise case
    stem = re.sub(r"[^a-zA-Z0-9]+", " ", stem)

    return stem.lower().strip()


def _find_alias_matches(
    filename: str,
    requirement_names: list[str],
) -> list[tuple[str, str, int]]:
    normalized = normalize_filename(filename)
    padded_name = f" {normalized} "

    configured = {
        name.casefold(): name
        for name in requirement_names
    }

    matches = []

    for category, aliases in FILENAME_ALIASES.items():
        if category.casefold() not in configured:
            continue

        for alias in aliases:
            normalized_alias = normalize_filename(alias)
            phrase = f" {normalized_alias} "

            if phrase in padded_name:
                matches.append(
                    (configured[category.casefold()], alias, len(normalized_alias))
                )

    return matches


def find_filename_categories(
    filename: str,
    requirement_names: list[str],
) -> set[str]:
    """Return all configured categories whose aliases occur in the filename."""
    return {
        category
        for category, _, _ in _find_alias_matches(filename, requirement_names)
    }


def match_filename(
    filename: str,
    requirement_names: list[str],
):
    """
    Match a filename against configured requirement categories.

    Returns:
        (category, matched_alias)

    Returns:
        (None, None) if no unambiguous category is found.
    """

    matches = _find_alias_matches(filename, requirement_names)

    if not matches:
        return None, None

    categories = {
        category
        for category, _, _ in matches
    }

    if len(categories) != 1:
        return None, None

    # Prefer the longest matching phrase.
    matches.sort(
        key=lambda item: item[2],
        reverse=True,
    )

    longest_length = matches[0][2]

    best_matches = [
        item
        for item in matches
        if item[2] == longest_length
    ]

    category, alias, _ = best_matches[0]

    return category, alias
