"""
Semantic filename classification for DocVerify.

IMPORTANT:
- Uses filename/title only.
- Does NOT read PDF, DOCX, or other file contents.
- Only considers categories configured in the Requirements table.
"""

import re
from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# These are similarity thresholds, NOT probabilities.
SIMILARITY_THRESHOLD = 0.40
AMBIGUITY_MARGIN = 0.05


# Descriptions represent the meaning and common filename variants
# of each document category.
#
# Keep these descriptions specific. Avoid assigning ambiguous terms
# such as "leaving document" to a category without stronger evidence.
CATEGORY_DESCRIPTIONS = {
    "Resume": [
        "resume",
        "curriculum vitae",
        "CV",
        "professional profile",
        "job applicant work history and qualifications",
        "candidate profile for a job application",
    ],

    "NOC": [
        "No Objection Certificate",
        "NOC",
        "no objection letter",
        "certificate stating that an organisation has no objection",
        "official permission or no objection document",
        "employer no objection certificate",
        "college no objection certificate",
        "university no objection certificate",
        "permission letter issued by an organisation",
    ],

    "Academic Transcript": [
        "academic transcript",
        "university transcript",
        "college transcript",
        "official record of academic courses and grades",
        "semester-wise academic record",
        "consolidated transcript of examination results",
        "statement of academic grades across semesters",
    ],

    "Marksheet": [
        "marksheet",
        "mark sheet",
        "examination marksheet",
        "exam result card",
        "result sheet",
        "grade sheet",
        "subject-wise marks and grades",
        "school or college examination scorecard",
        "statement of marks for an examination",
    ],

    "Degree / Provisional Certificate": [
        "degree certificate",
        "provisional degree certificate",
        "provisional certificate",
        "graduation certificate",
        "university degree award certificate",
        "certificate confirming completion of a degree",
    ],

    "Identity Proof": [
        "identity proof",
        "identity document",
        "government identity card",
        "Aadhaar card",
        "PAN card",
        "passport",
        "voter identity card",
        "driving licence",
        "government-issued proof of identity",
    ],

    "Experience / Internship Certificate": [
        "experience certificate",
        "work experience certificate",
        "employment certificate",
        "employment verification letter",
        "internship certificate",
        "internship completion certificate",
        "internship experience letter",
        "work experience letter",
        "relieving letter from an employer",
        "certificate confirming completion of an internship",
        "letter confirming an employee's period of service",
    ],
}


@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformer model once."""
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=32)
def get_category_embeddings(category_names: tuple):
    """
    Generate and cache category-description embeddings.

    Only categories supplied by the database are included.
    """

    model = get_model()

    category_data = []

    for category in category_names:
        descriptions = CATEGORY_DESCRIPTIONS.get(
            category,
            [category],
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


def normalize_filename_title(filename: str) -> str:
    """
    Remove the extension and normalize separators/punctuation.

    This changes only the filename string. It does not inspect file content.
    """

    title = Path(filename).stem
    title = re.sub(r"[_\-]+", " ", title)
    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\s+", " ", title)

    return title.strip()


def _empty_result(reason: str) -> dict:
    """Return a consistent needs_review result."""
    return {
        "detected_type": None,
        "suggested_type": None,
        "best_similarity": None,
        "decision": "needs_review",
        "matches": [],
        "reason": reason,
    }


def match_filename_semantically(
    filename: str,
    requirement_names: list[str],
) -> dict:
    """
    Classify a filename using semantic similarity.

    Args:
        filename:
            Original uploaded filename.

        requirement_names:
            Category names retrieved from the Requirements table.

    Returns:
        Dictionary containing the suggested category, similarity
        score, decision, and ranked category matches.
    """

    # 1. Normalize the filename. Only its stem is analysed.
    filename_title = normalize_filename_title(filename)

    if not filename_title:
        return _empty_result("Filename is empty.")

    if not requirement_names:
        return _empty_result("No document categories are configured.")

    # 2. Remove duplicate category names while preserving order.
    categories = tuple(dict.fromkeys(
        name.strip()
        for name in requirement_names
        if isinstance(name, str) and name.strip()
    ))

    if not categories:
        return _empty_result(
            "No valid document categories are configured."
        )

    # 3. Encode the filename and configured category descriptions.
    model = get_model()

    category_data, description_embeddings = (
        get_category_embeddings(categories)
    )

    filename_embedding = model.encode(
        filename_title,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    # 4. Compare the filename against every category description.
    similarities = util.cos_sim(
        filename_embedding,
        description_embeddings,
    )[0]

    # 5. Keep the highest similarity for each category.
    results = []
    position = 0

    for item in category_data:
        description_count = len(item["descriptions"])

        category_scores = similarities[
            position:position + description_count
        ]

        best_score = float(category_scores.max().item())

        results.append({
            "category": item["name"],
            "similarity": round(best_score, 4),
        })

        position += description_count

    # 6. Highest-scoring category first.
    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    best_match = results[0]
    best_category = best_match["category"]
    best_score = best_match["similarity"]

    second_score = (
        results[1]["similarity"]
        if len(results) > 1
        else 0.0
    )

    margin = best_score - second_score

    # 7. Weak match: do not force a category.
    if best_score < SIMILARITY_THRESHOLD:
        return {
            "detected_type": None,
            "suggested_type": best_category,
            "best_similarity": best_score,
            "decision": "needs_review",
            "matches": results[:3],
            "reason": (
                "Filename semantic similarity is below "
                "the required threshold."
            ),
        }

    # 8. Close competing matches: require manual review.
    if margin < AMBIGUITY_MARGIN:
        return {
            "detected_type": None,
            "suggested_type": best_category,
            "best_similarity": best_score,
            "decision": "needs_review",
            "matches": results[:3],
            "reason": (
                "Multiple document categories have similar "
                "filename similarity scores."
            ),
        }

    # 9. Strong enough and sufficiently distinct match.
    return {
        "detected_type": best_category,
        "suggested_type": best_category,
        "best_similarity": best_score,
        "decision": "matched",
        "matches": results[:3],
        "reason": (
            "Category identified through semantic filename matching."
        ),
    }
