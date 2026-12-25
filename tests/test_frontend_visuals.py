import pytest

from frontend_visuals import ranked_visual_candidates


@pytest.mark.parametrize(
    "category",
    ["Bottle", "Monitor", "Fire Extinguisher"],
)
def test_visual_suggestion_preserves_top_category_and_score(category):
    visual_validation = {
        "visual_executed": True,
        "visual_matches": [
            {"requirement_name": category, "similarity": 0.0449155792593956},
            {"requirement_name": "Other", "similarity": 0.026473652571439743},
        ],
    }

    candidates = ranked_visual_candidates(visual_validation)

    assert candidates[0] == {
        "requirement_name": category,
        "similarity": 0.0449155792593956,
    }


def test_visual_candidates_are_sorted_and_invalid_rows_are_ignored():
    visual_validation = {
        "visual_matches": [
            {"requirement_name": "Monitor", "similarity": 0.026473652571439743},
            {"requirement_name": "Bottle", "similarity": 0.0449155792593956},
            {"requirement_name": "Invalid", "similarity": float("nan")},
            {"requirement_name": "Missing score"},
        ],
    }

    candidates = ranked_visual_candidates(visual_validation)

    assert [candidate["requirement_name"] for candidate in candidates] == [
        "Bottle",
        "Monitor",
    ]
