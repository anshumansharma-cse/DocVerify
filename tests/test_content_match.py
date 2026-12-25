import torch

from services import content_match


class _FakeModel:
    """Deterministic lightweight embedding stub for offline unit tests."""

    def __init__(self, target_map: dict[str, list[float]]):
        self.target_map = target_map

    def encode(self, texts, convert_to_tensor=True, normalize_embeddings=True):
        if isinstance(texts, str):
            vec = self._vector_for(texts)
            return torch.tensor(vec, dtype=torch.float32)

        vectors = [self._vector_for(item) for item in texts]
        return torch.tensor(vectors, dtype=torch.float32)

    def _vector_for(self, text: str) -> list[float]:
        lowered = text.lower()
        for key, vec in self.target_map.items():
            if key in lowered:
                return vec
        return [0.0, 0.0, 0.0, 1.0]


REQUIREMENTS = [
    "Resume",
    "NOC",
    "Academic Transcript",
    "Marksheet",
    "Degree / Provisional Certificate",
    "Identity Proof",
    "Experience / Internship Certificate",
]


def _setup_fake_model(monkeypatch, mapping: dict[str, list[float]]):
    content_match.get_content_category_embeddings.cache_clear()
    monkeypatch.setattr(content_match, "get_model", lambda: _FakeModel(mapping))


def test_hybrid_content_match_confirms_resume(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "resume": [1.0, 0.0, 0.0, 0.0],
            "anshuman": [1.0, 0.0, 0.0, 0.0],
            "no objection": [0.0, 1.0, 0.0, 0.0],
        },
    )
    resume_text = (
        "Anshuman Sharma\n"
        "Email: anshuman@example.com\n"
        "Work Experience: Software Engineer\n"
        "Education: B.Tech CSE\n"
        "Skills: Python, FastAPI"
    )

    result = content_match.classify_document_content(resume_text, REQUIREMENTS)

    assert result["content_detected_type"] == "Resume"
    assert result["content_suggested_type"] == "Resume"
    assert result["decision_hint"] == "matched"
    assert result["content_similarity"] == 1.0
    assert len(result["matched_cues"]) >= 2


def test_hybrid_content_match_confirms_noc(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "no objection": [1.0, 0.0, 0.0, 0.0],
            "resume": [0.0, 1.0, 0.0, 0.0],
        },
    )
    noc_text = (
        "To Whom It May Concern,\n"
        "This is to certify that the Head of Department has no objection "
        "in permitting the student to attend the internship."
    )

    result = content_match.classify_document_content(noc_text, REQUIREMENTS)

    assert result["content_detected_type"] == "NOC"
    assert result["decision_hint"] == "matched"
    assert "no_objection_phrase" in result["matched_cues"]


def test_high_similarity_without_cues_returns_needs_review(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "resume": [1.0, 0.0, 0.0, 0.0],
            "generic text": [1.0, 0.0, 0.0, 0.0],
        },
    )
    # Matches embedding vector for "resume" via "generic text", but has 0 resume cues
    result = content_match.classify_document_content(
        "This is some generic text without structured sections.",
        REQUIREMENTS,
    )

    assert result["content_detected_type"] is None
    assert result["decision_hint"] == "needs_review"


def test_ambiguous_similarity_returns_needs_review(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "marksheet": [0.99, 0.14, 0.0, 0.0],
            "academic transcript": [0.98, 0.19, 0.0, 0.0],
            "statement of marks": [0.99, 0.15, 0.0, 0.0],
        },
    )
    # Satisfies cues for both Marksheet and Academic Transcript so both are eligible
    text = (
        "Statement of Marks and Academic Transcript Semester 4: "
        "Subject Mathematics, Marks Obtained 95, Total Marks 100, Credits 4, CGPA 9.1."
    )

    result = content_match.classify_document_content(text, REQUIREMENTS)

    assert result["content_detected_type"] is None
    assert result["decision_hint"] == "needs_review"
    assert "similar" in result["reason"].lower()


def test_cue_failing_competitor_does_not_defeat_qualified_category(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "no objection": [0.85, 0.52, 0.0, 0.0],
            "experience certificate": [0.90, 0.43, 0.0, 0.0],
            "internship": [0.90, 0.43, 0.0, 0.0],
        },
    )
    noc_text = (
        "To Whom It May Concern, Head of Department has no objection "
        "in permitting the student to attend the internship."
    )

    result = content_match.classify_document_content(noc_text, REQUIREMENTS)

    assert result["content_detected_type"] == "NOC"
    assert result["decision_hint"] == "matched"


def test_below_threshold_returns_needs_review(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "resume": [1.0, 0.0, 0.0, 0.0],
            "job applicant": [1.0, 0.0, 0.0, 0.0],
            "unrelated": [0.1, 0.99, 0.0, 0.0],
        },
    )
    text = (
        "Unrelated note email: test@example.com "
        "with Education and Experience keywords."
    )

    result = content_match.classify_document_content(text, ["Resume"])

    assert result["content_detected_type"] is None
    assert result["decision_hint"] == "needs_review"


def test_internship_title_and_role_cues_confirm_slightly_low_similarity(monkeypatch):
    class _InternshipModel:
        def encode(self, texts, convert_to_tensor=True, normalize_embeddings=True):
            def vector(text):
                if text.startswith("INTERNSHIP COMPLETION CERTIFICATE"):
                    return [1.0, 0.0, 0.0]
                if "internship" in text.lower():
                    return [0.34, (1 - 0.34**2) ** 0.5, 0.0]
                return [0.0, 1.0, 0.0]

            if isinstance(texts, str):
                return torch.tensor(vector(texts), dtype=torch.float32)
            return torch.tensor([vector(text) for text in texts], dtype=torch.float32)

    content_match.get_content_category_embeddings.cache_clear()
    monkeypatch.setattr(content_match, "get_model", lambda: _InternshipModel())
    text = (
        "INTERNSHIP COMPLETION CERTIFICATE. This certifies the person's "
        "work. Backend Engineering Intern."
    )

    result = content_match.classify_document_content(text, REQUIREMENTS)

    assert result["content_detected_type"] == "Experience / Internship Certificate"
    assert result["content_similarity"] == 0.34
    assert set(result["matched_cues"]) == {"experience_title", "role_context"}
    assert result["decision_hint"] == "matched"


def test_unconfigured_category_returns_needs_review(monkeypatch):
    _setup_fake_model(
        monkeypatch,
        {
            "medical certificate": [1.0, 0.0, 0.0, 0.0],
        },
    )

    result = content_match.classify_document_content(
        "Official Medical Certificate signed by doctor.",
        ["Medical Certificate"],
    )

    assert result["content_detected_type"] is None
    assert result["decision_hint"] == "needs_review"
    assert "no content identification rules" in result["reason"].lower()


def test_empty_content_returns_needs_review():
    result = content_match.classify_document_content("   \n  ", REQUIREMENTS)

    assert result["content_detected_type"] is None
    assert result["decision_hint"] == "needs_review"


def test_negated_designation_does_not_count_as_role_context():
    text = (
        "EXPERIENCE CERTIFICATE. No employer, tenure, designation "
        "or issuing authority details are provided."
    )
    cues = content_match.score_content_cues(
        text,
        ["Experience / Internship Certificate"],
    )["Experience / Internship Certificate"]

    assert cues["matched_cues"] == ["experience_title"]
    assert cues["cues_satisfied"] is False


def test_positive_designation_field_counts_as_role_context():
    text = "EXPERIENCE CERTIFICATE. Designation: Junior Engineer."
    cues = content_match.score_content_cues(
        text,
        ["Experience / Internship Certificate"],
    )["Experience / Internship Certificate"]

    assert "role_context" in cues["matched_cues"]
