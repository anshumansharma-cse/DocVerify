
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer, util
from sqlmodel import Session, select

from database import engine
from models import Requirement


# Load model once, not on every upload
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Experimental threshold — calibrate using actual test files later
THRESHOLD = 0.35


def tokenize_filename(filename: str) -> list[str]:
    """Remove extension and split filename into tokens."""
    name = Path(filename).stem
    return [
        token for token in re.split(r"[_\-\s.]+", name)
        if token
    ]


def match_document(filename: str) -> dict:
    tokens = tokenize_filename(filename)
    filename_text = " ".join(tokens)

    # Fetch document categories from database
    with Session(engine) as session:
        requirements = session.exec(
            select(Requirement)
        ).all()

        requirement_names = [r.name for r in requirements]

    # Handle empty checklist
    if not requirement_names:
        return {
            "filename": filename,
            "tokens": tokens,
            "detected_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": []
        }

    # Generate embeddings
    filename_embedding = model.encode(
        filename_text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    requirement_embeddings = model.encode(
        requirement_names,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    # Cosine similarity
    scores = util.cos_sim(
        filename_embedding,
        requirement_embeddings
    )[0]

    results = []

    for index, requirement in enumerate(requirement_names):
        score = float(scores[index])

        results.append({
            "requirement": requirement,
            "similarity": round(score, 4),
            "threshold": THRESHOLD,
            "matched": score >= THRESHOLD
        })

    # Highest scoring requirement
    best_match = max(
        results,
        key=lambda item: item["similarity"]
    )

    if best_match["matched"]:
        decision = "matched"
        detected_type = best_match["requirement"]
    else:
        decision = "needs_review"
        detected_type = None

    return {
        "filename": filename,
        "tokens": tokens,
        "detected_type": detected_type,
        "decision": decision,
        "best_similarity": best_match["similarity"],
        "matches": results
    }
