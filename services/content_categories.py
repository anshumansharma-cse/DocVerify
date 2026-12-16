"""
Declarative, configurable category identification definitions for Phase 2A.

IMPORTANT:
- These are provisional content-identification cues for Phase 2A only.
- They are NOT Phase 2B mandatory-field requirements and must not be treated
  as authoritative production acceptance rules.
- Categories missing from this registry (or lacking sufficient evidence)
  produce `needs_review` rather than automatic confirmation.
"""

CONTENT_CATEGORIES: dict[str, dict] = {
    "Resume": {
        "descriptions": [
            "candidate resume curriculum vitae with work experience education and skills",
            "job applicant professional summary employment history and technical skills",
            "summary work experience education technical skills projects email phone",
            "software engineer developer intern bachelor of technology skills experience projects",
        ],
        "cue_patterns": [
            ("contact_email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            ("experience_section", r"\b(work\s+experience|experience|employment\s+history)\b"),
            ("education_section", r"\b(education|academic\s+qualifications?)\b"),
            ("skills_section", r"\b(skills|technical\s+skills|competencies)\b"),
            ("projects_section", r"\b(projects|key\s+projects)\b"),
        ],
        "min_cues": 2,
    },
    "NOC": {
        "descriptions": [
            "no objection certificate issued by an employer college or university",
            "official letter stating an organisation has no objection to participation or internship",
        ],
        "cue_patterns": [
            ("no_objection_phrase", r"\b(no\s+objection(?:\s+certificate)?|noc)\b"),
            ("permission_context", r"\b(no\s+objection\s+in|hereby\s+permitted|has\s+no\s+objection|bonafide)\b"),
            ("issuing_authority", r"\b(to\s+whom\s+it\s+may\s+concern|principal|dean|registrar|hr|manager|head\s+of\s+department)\b"),
        ],
        "min_cues": 2,
    },
    "Academic Transcript": {
        "descriptions": [
            "official university or college academic transcript listing courses credits and grades across semesters",
            "consolidated academic record of semester grades gpa and cgpa",
        ],
        "cue_patterns": [
            ("transcript_title", r"\b(academic\s+transcript|official\s+transcript|consolidated\s+transcript|transcript)\b"),
            ("semester_record", r"\b(semester|trimester|academic\s+year)\b"),
            ("gpa_cgpa", r"\b(cgpa|sgpa|gpa|grade\s+point)\b"),
            ("credits_courses", r"\b(credits?|course\s+code|courses?)\b"),
        ],
        "min_cues": 2,
    },
    "Marksheet": {
        "descriptions": [
            "examination marksheet or statement of marks showing subject wise marks obtained and total marks",
            "school or college exam result sheet with marks and pass status",
        ],
        "cue_patterns": [
            ("marksheet_title", r"\b(marksheet|mark\s+sheet|statement\s+of\s+marks|grade\s+sheet)\b"),
            ("marks_obtained", r"\b(marks\s+obtained|max(?:imum)?\s+marks|total\s+marks)\b"),
            ("subject_result", r"\b(subject|roll\s+no|roll\s+number|percentage|pass|result)\b"),
        ],
        "min_cues": 2,
    },
    "Degree / Provisional Certificate": {
        "descriptions": [
            "university degree certificate or provisional degree certificate conferred upon graduation",
            "official graduation certificate confirming completion of bachelor or master degree",
        ],
        "cue_patterns": [
            ("degree_title", r"\b(degree\s+certificate|provisional\s+(?:degree\s+)?certificate|bachelor\s+of|master\s+of)\b"),
            ("conferral_phrase", r"\b(conferred|awarded\s+the\s+degree|admitted\s+to\s+the\s+degree|completed\s+all\s+requirements)\b"),
            ("university_seal", r"\b(university|chancellor|vice[\s-]+chancellor|registrar|convocation)\b"),
        ],
        "min_cues": 2,
    },
    "Identity Proof": {
        "descriptions": [
            "government issued identity proof document such as aadhaar card pan card passport or voter id",
            "official national identification card with date of birth and identification number",
        ],
        "cue_patterns": [
            ("id_document_name", r"\b(aadhaar|uidai|permanent\s+account\s+number|income\s+tax\s+department|passport|republic\s+of\s+india|election\s+commission|driving\s+licen[cs]e)\b"),
            ("identity_fields", r"\b(date\s+of\s+birth|dob|gender|father'?s\s+name|passport\s+no)\b"),
            ("govt_header", r"\b(government\s+of\s+india|unique\s+identification\s+authority)\b"),
        ],
        "min_cues": 2,
    },
    "Experience / Internship Certificate": {
        "descriptions": [
            "work experience certificate or internship completion letter confirming tenure and role at an organisation",
            "employer relieving or internship certificate stating employment period and designation",
        ],
        "cue_patterns": [
            ("experience_title", r"\b(experience\s+certificate|internship\s+(?:completion\s+)?certificate|relieving\s+letter|service\s+certificate)\b"),
            ("tenure_phrase", r"\b(worked\s+(?:with|as)|served\s+as|completed\s+(?:his|her|their)?\s*internship|from\s+\d|duration)\b"),
            ("role_context", r"\b(designation\s*[:=-]\s*\w+|intern|software\s+engineer|employee|conduct\s+and\s+performance)\b"),
        ],
        "min_cues": 2,
    },
}
