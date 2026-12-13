
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer, util
from sqlmodel import Session, select

from database import engine
from models import Requirement


# Load once when the module is imported.
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

THRESHOLD = 0.35
AMBIGUITY_MARGIN = 0.05

CATEGORY_DESCRIPTIONS = {
    "Resume": (
        "A professional curriculum vitae or resume describing "
        "a candidate's education, technical skills, projects, "
        "professional experience, internships and achievements."
    ),
    "NOC": (
        "A formal No Objection Certificate issued by an institution, "
        "employer or authority explicitly granting permission or "
        "stating that it has no objection to a specified activity."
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
    "NOC": [
        "no objection certificate",
        "we have no objection",
        "has no objection",
        "hereby grant permission",
        "is permitted to",
        "permission is hereby granted",
        "issuing authority",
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

# Recognise strong category signals in filenames.
FILENAME_HINTS = {
    "Resume": ["resume", "cv", "curriculum vitae"],
    "NOC": ["noc", "no objection"],
    "Academic Transcript": ["transcript"],
    "Marksheet": ["marksheet", "mark sheet", "marks"],
    "Degree / Provisional Certificate": [
        "degree", "provisional certificate"
    ],
    "Identity Proof": [
        "identity", "aadhaar", "aadhar", "passport", "pan card"
    ],
    "Experience / Internship Certificate": [
        "experience certificate", "internship certificate"
    ],
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def split_into_chunks(text: str, chunk_size=180, overlap=40):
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


def detect_filename_category(filename: str):
    filename_text = normalize_text(
        Path(filename).stem.replace("_", " ").replace("-", " ")
    )

    detected = []

    for category, hints in FILENAME_HINTS.items():
        if any(hint in filename_text for hint in hints):
            detected.append(category)

    # Only trust a single unambiguous filename hint.
    if len(detected) == 1:
        return detected[0]

    return None


def check_noc_evidence(content: str):
    """
    NOC requires explicit certificate/permission language.
    Generic administrative phrases are not sufficient.
    """

    explicit_phrases = [
        "no objection certificate",
        "we have no objection",
        "has no objection",
        "hereby grant permission",
        "permission is hereby granted",
        "is permitted to",
    ]

    return any(phrase in content for phrase in explicit_phrases)


def match_document(extracted_text: str, filename: str = "") -> dict:

    content = normalize_text(extracted_text)

    filename_text = normalize_text(
        Path(filename).stem.replace("_", " ").replace("-", " ")
    )

    filename_hint = detect_filename_category(filename)

    if not content:
        return {
            "detected_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "content",
            "filename_hint": filename_hint,
            "conflict": False,
            "reason": "No extractable document text."
        }

    with Session(engine) as session:
        requirements = session.exec(select(Requirement)).all()

    requirement_names = [r.name for r in requirements]

    if not requirement_names:
        return {
            "detected_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "content",
            "filename_hint": filename_hint,
            "conflict": False,
            "reason": "No checklist requirements configured."
        }

    chunks = split_into_chunks(content)

    if not chunks:
        return {
            "detected_type": None,
            "decision": "needs_review",
            "best_similarity": 0.0,
            "matches": [],
            "match_method": "content",
            "filename_hint": filename_hint,
            "conflict": False,
            "reason": "Document text could not be processed."
        }

    chunk_embeddings = model.encode(
        chunks,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    filename_embedding = None

    if filename_text:
        filename_embedding = model.encode(
            filename_text,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

    results = []

    for category in requirement_names:

        description = CATEGORY_DESCRIPTIONS.get(
            category, category
        )

        category_embedding = model.encode(
            description,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        content_scores = util.cos_sim(
            category_embedding,
            chunk_embeddings
        )[0]

        content_score = float(content_scores.max())

        filename_score = 0.0

        if filename_embedding is not None:
            filename_score = float(
                util.cos_sim(
                    category_embedding,
                    filename_embedding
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
            "matched": final_score >= THRESHOLD,
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    best_match = results[0]
    second_match = results[1] if len(results) > 1 else None

    detected_type = best_match["requirement"]
    best_score = best_match["similarity"]

    conflict = (
        filename_hint is not None
        and filename_hint != detected_type
    )

    ambiguous = (
        second_match is not None
        and second_match["similarity"] >= THRESHOLD
        and best_score - second_match["similarity"] < AMBIGUITY_MARGIN
    )

    # NOC needs explicit evidence.
    noc_evidence = check_noc_evidence(content)

    if detected_type == "NOC" and not noc_evidence:
        decision = "needs_review"
        reason = "NOC classification lacks explicit permission evidence."

    elif conflict:
        decision = "needs_review"
        reason = (
            f"Filename suggests {filename_hint}, "
            f"but document content suggests {detected_type}."
        )

    elif ambiguous:
        decision = "needs_review"
        reason = "Multiple document categories have similar scores."

    elif best_score < THRESHOLD:
        decision = "needs_review"
        reason = "No category crossed the similarity threshold."

    else:
        decision = "matched"
        reason = "Document category identified from content."

    print("\n========== CLASSIFICATION DEBUG ==========")
    print("Filename:", filename)
    print("Filename hint:", filename_hint)
    print("Top category:", detected_type)
    print("Top score:", best_score)
    print("Conflict:", conflict)
    print("Ambiguous:", ambiguous)

    for item in results:
        print(
            item["requirement"],
            "| score:", item["similarity"],
            "| keywords:", item["matched_keywords"]
        )

    print("Decision:", decision)
    print("Reason:", reason)
    print("==========================================\n")

    return {
        "detected_type": detected_type if decision == "matched" else None,
        "suggested_type": detected_type,
        "decision": decision,
        "best_similarity": best_score,
        "matches": results,
        "match_method": "content",
        "filename_hint": filename_hint,
        "conflict": conflict,
        "ambiguous": ambiguous,
        "noc_evidence": noc_evidence,
        "reason": reason,
    }
