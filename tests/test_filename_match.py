
from services.filename_match import find_filename_categories, match_filename


# Simulated checklist categories from the Requirements table.
REQUIREMENTS = [
    "Resume",
    "NOC",
    "Academic Transcript",
    "Marksheet",
    "Degree / Provisional Certificate",
    "Identity Proof",
    "Experience / Internship Certificate",
]


# --------------------------------------------------
# NOC TESTS
# --------------------------------------------------

def test_noc_pdf():
    assert match_filename(
        "NOC.pdf",
        REQUIREMENTS
    ) == ("NOC", "noc")


def test_full_noc_name():
    assert match_filename(
        "No_Objection_Certificate.pdf",
        REQUIREMENTS
    ) == ("NOC", "no objection certificate")


def test_attached_noc():
    assert match_filename(
        "AnshumanNOC.pdf",
        REQUIREMENTS
    ) == ("NOC", "noc")


def test_camelcase_noc():
    assert match_filename(
        "NoObjectionCertificate.pdf",
        REQUIREMENTS
    ) == ("NOC", "no objection certificate")


def test_hyphenated_noc():
    assert match_filename(
        "Anshuman-NOC.pdf",
        REQUIREMENTS
    ) == ("NOC", "noc")


# --------------------------------------------------
# OTHER DOCUMENT TESTS
# --------------------------------------------------

def test_resume():
    assert match_filename(
        "My_Resume.pdf",
        REQUIREMENTS
    ) == ("Resume", "resume")


def test_attached_resume():
    assert match_filename(
        "MyResume.pdf",
        REQUIREMENTS
    ) == ("Resume", "resume")


def test_transcript():
    assert match_filename(
        "Academic_Transcript.pdf",
        REQUIREMENTS
    ) == ("Academic Transcript", "academic transcript")


def test_marksheet():
    assert match_filename(
        "Semester_Marksheet.pdf",
        REQUIREMENTS
    ) == ("Marksheet", "marksheet")


def test_degree_certificate():
    assert match_filename(
        "Degree_Certificate.pdf",
        REQUIREMENTS
    ) == ("Degree / Provisional Certificate", "degree certificate")


def test_id_suffix_matches_identity_proof():
    assert match_filename(
        "Anshuman_Sharma_SRM_id.jpeg",
        REQUIREMENTS,
    ) == ("Identity Proof", "id")
    assert match_filename(
        "bijendra_id.jpg",
        REQUIREMENTS,
    ) == ("Identity Proof", "id")


# --------------------------------------------------
# NEGATIVE TESTS
# --------------------------------------------------

def test_no_false_noc_match():
    assert match_filename(
        "knockout_report.pdf",
        REQUIREMENTS
    ) == (None, None)


def test_unknown_filename():
    assert match_filename(
        "random_document.pdf",
        REQUIREMENTS
    ) == (None, None)


def test_filename_matching_multiple_categories_is_ambiguous():
    filename = "16_mismatch_noc_filename_resume_content.docx"

    assert find_filename_categories(filename, REQUIREMENTS) == {"NOC", "Resume"}
    assert match_filename(filename, REQUIREMENTS) == (None, None)


def test_noc_not_in_requirements():
    categories_without_noc = [
        "Resume",
        "Marksheet",
    ]

    assert match_filename(
        "NOC.pdf",
        categories_without_noc
    ) == (None, None)


def test_bottle_filename_alias_routes_only_when_bottle_is_configured():
    requirements = ["Bottle", "Monitor", "Fire Extinguisher"]

    assert match_filename("MyBottle.jpg", requirements) == ("Bottle", "my bottle")
    assert match_filename("My_Bottle.jpg", requirements) == ("Bottle", "my bottle")
    assert match_filename("AnshumanBottle.jpg", requirements) == (None, None)
    assert match_filename("CCTV_1.jpg", requirements) == (None, None)
    assert match_filename("Bottle.jpg", ["Monitor"]) == (None, None)
