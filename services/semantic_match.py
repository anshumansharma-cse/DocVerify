
import re
from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer, util
from sqlmodel import Session, select

from database import engine
from models import Requirement


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

THRESHOLD = 0.35
AMBIGUITY_MARGIN = 0.05

# NOC is intentionally excluded.
# NOC classification is handled exclusively by filename matching.
CATEGORY_DESCRIPTIONS = {
    "Resume": (
        "A professional curriculum vitae or resume describing "
        "a candidate's education, technical skills, projects, "
        "professional experience, internships and achievements."
    ),
    "Academic Transcript": (
        "An official university academic transcript listing courses, "
        "subjects, semester-wise grades, credits and CGPA."
    ),
    "Marksheet": (
        "An examination marksheet showing subject-wise marks, "
        "grades, percentage and examination results."
    ),
    "Degree / Provisional Certificate": (
        "An official university degree or provisional certificate "
        "confirming completion of an academic programme."
    ),
    "Identity Proof": (
        "An identity document containing a person's name, photograph, "
        "date of birth, address or government identification details."
    ),
    "Experience / Internship Certificate": (
        "An official employment experience or internship certificate "
        "confirming an individual's role, organisation, duration "
        "and responsibilities."
    ),
}

CATEGORY_KEYWORDS = {
    "Resume": [
        "professional summary",
        "career objective",
        "technical skills",
        "work experience",
        "education",
        "projects",
        "internship",
        "programming languages",
        "professional experience",
        "linkedin",
        "github",
    ],
    "Academic Transcript": [
        "academic transcript",
        "semester wise grades",
        "course credits",
        "cumulative grade point average",
        "grade point average",
        "transcript of records",
    ],
    "Marksheet": [
        "marksheet",
        "statement of marks",
        "subject wise marks",
        "total marks obtained",
        "examination results",
        "percentage obtained",
    ],
    "Degree / Provisional Certificate": [
        "degree certificate",
        "provisional certificate",
        "degree awarded",
        "successfully completed the degree",
        "bachelor of technology",
    ],
    "Identity Proof": [
        "identity card",
        "date of birth",
        "government of india",
        "identification number",
        "permanent account number",
    ],
    "Experience / Internship Certificate": [
        "internship completion certificate",
        "certificate of experience",
        "employment certificate",
        "worked as",
        "tenure of employment",
    ],
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def split_into_chunks(
    text: str,
    chunk_size: int = 180,
    overlap: int = 40,
) -> list[str]:
    words = text.split()

    if not words:
        return []

    step = chunk_size - overlap

    if step <= 0:
        raise ValueError("chunk_size must be greater than overlap")

    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), step)
    ]


@lru_cache(maxsize=1)
def get_model():
    """Load the embedding model only when semantic matching is needed."""
    return SentenceTransformer(MODEL_NAME)


def match_document(
    extracted_text: str,
    filename: str = "",
    requirement_names: list[str] | None = None,
) -> dict:
    """
    Classify extracted document text against configured requirements.

    NOC is deliberately excluded from semantic classification.

    Returns similarity scores and a suggested category.
    """

    content = normalize_text(extracted_text)

    filename_text = normalize_text(
        Path(filename).stem.replace("_", " ").replace("-", " ")
    )

    if not content:
        return {
            "detected_type": None,
            "suggested_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "semantic",
            "ambiguous": False,
            "reason": "No extractable document text.",
        }

    # Fetch requirements only if the caller did not provide them.
    if requirement_names is None:
        with Session(engine) as session:
            requirements = session.exec(
                select(Requirement)
            ).all()

            requirement_names = [
                requirement.name for requirement in requirements
            ]

    # Exclude NOC regardless of database configuration.
    categories = [
        name for name in requirement_names
        if name.casefold() != "noc"
    ]

    if not categories:
        return {
            "detected_type": None,
            "suggested_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "semantic",
            "ambiguous": False,
            "reason": "No semantic classification categories configured.",
        }

    chunks = split_into_chunks(content)

    if not chunks:
        return {
            "detected_type": None,
            "suggested_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "semantic",
            "ambiguous": False,
            "reason": "Document text could not be processed.",
        }

    model = get_model()

    chunk_embeddings = model.encode(
        chunks,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    filename_embedding = None

    if filename_text:
        filename_embedding = model.encode(
            filename_text,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    results = []

    for category in categories:
        description = CATEGORY_DESCRIPTIONS.get(
            category,
            category,
        )

        category_embedding = model.encode(
            description,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        content_scores = util.cos_sim(
            category_embedding,
            chunk_embeddings,
        )[0]

        content_score = float(content_scores.max())

        filename_score = 0.0

        if filename_embedding is not None:
            filename_score = float(
                util.cos_sim(
                    category_embedding,
                    filename_embedding,
                )[0][0]
            )

        keywords = CATEGORY_KEYWORDS.get(category, [])

        matched_keywords = [
            keyword for keyword in keywords
            if keyword in content
        ]

        keyword_score = (
            len(matched_keywords) / len(keywords)
            if keywords else 0.0
        )

        final_score = (
            0.75 * content_score
            + 0.10 * max(filename_score, 0)
            + 0.15 * keyword_score
        )

        results.append({
            "requirement": category,
            "similarity": round(final_score, 4),
            "content_similarity": round(content_score, 4),
            "filename_similarity": round(filename_score, 4),
            "keyword_score": round(keyword_score, 4),
            "keyword_hits": len(matched_keywords),
            "matched_keywords": matched_keywords,
            "threshold": THRESHOLD,
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    best_match = results[0]
    second_match = results[1] if len(results) > 1 else None

    suggested_type = best_match["requirement"]
    best_score = best_match["similarity"]

    ambiguous = (
        second_match is not None
        and second_match["similarity"] >= THRESHOLD
        and best_score - second_match["similarity"] < AMBIGUITY_MARGIN
    )

    if ambiguous:
        decision = "needs_review"
        reason = "Multiple document categories have similar scores."

    elif best_score < THRESHOLD:
        decision = "needs_review"
        reason = "No category crossed the similarity threshold."

    else:
        decision = "matched"
        reason = "Document category identified through semantic matching."


    return {
        "detected_type": (
            suggested_type if decision == "matched" else None
        ),
        "suggested_type": suggested_type,
        "decision": decision,
        "best_similarity": best_score,
        "matches": results,
        "match_method": "semantic",
        "ambiguous": ambiguous,
        "reason": reason,
    }
