from models import Requirement
from services.visual_categories import get_visual_category_names


def test_visual_candidates_come_from_image_only_requirement_configuration():
    requirements = [
        Requirement(name="Bottle", allowed_extensions='[".jpg", ".jpeg"]'),
        Requirement(name="Monitor", allowed_extensions='[".jpg", ".jpeg"]'),
        Requirement(
            name="Fire Extinguisher",
            allowed_extensions='[".jpg", ".jpeg"]',
        ),
        Requirement(name="Resume", allowed_extensions='[".pdf", ".jpg"]'),
        Requirement(name="NOC", allowed_extensions='[".pdf", ".docx"]'),
        Requirement(name="Unknown image category", allowed_extensions='[".png"]'),
    ]

    assert get_visual_category_names(requirements) == [
        "Bottle",
        "Monitor",
        "Fire Extinguisher",
        "Unknown image category",
    ]


def test_invalid_allowlists_do_not_become_visual_candidates():
    requirements = [
        Requirement(name="Malformed", allowed_extensions="not-json"),
        Requirement(name="Unsupported", allowed_extensions='[".gif"]'),
        Requirement(name="Empty", allowed_extensions="[]"),
    ]

    assert get_visual_category_names(requirements) == []
