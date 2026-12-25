
"""
Declarative content-identification definitions for DocVerify.

These rules identify document categories from extracted text.
They are classification evidence, not authenticity verification
or mandatory-field validation rules.

Identity Proof is intentionally a unified category:
- Government identity documents
- Student / college identity cards
- Employee identity cards
- Other officially issued identity cards
"""

CONTENT_CATEGORIES: dict[str, dict] = {
    "Resume": {
        "descriptions": [
            "candidate resume curriculum vitae with work experience education and skills",
            "job applicant professional summary employment history and technical skills",
            "professional profile containing projects education skills and contact information",
            "software engineer developer intern bachelor of technology skills experience projects",
        ],
        "cue_patterns": [
            (
                "contact_email",
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            ),
            (
                "experience_section",
                r"\b(work\s+experience|experience|employment\s+history)\b",
            ),
            (
                "education_section",
                r"\b(education|academic\s+qualifications?)\b",
            ),
            (
                "skills_section",
                r"\b(skills|technical\s+skills|competencies)\b",
            ),
            (
                "projects_section",
                r"\b(projects|key\s+projects)\b",
            ),
        ],
        "min_cues": 2,
    },

    "NOC": {
        "descriptions": [
            "no objection certificate issued by an employer college or university",
            "official permission letter stating that an organisation has no objection",
            "institutional no objection certificate for internship employment or participation",
        ],
        "cue_patterns": [
            (
                "no_objection_phrase",
                r"\b(no\s+objection(?:\s+certificate)?|noc)\b",
            ),
            (
                "permission_context",
                r"\b(hereby\s+permitted|has\s+no\s+objection|"
                r"no\s+objection\s+in|permission\s+is\s+granted)\b",
            ),
            (
                "issuing_authority",
                r"\b(to\s+whom\s+it\s+may\s+concern|principal|dean|"
                r"registrar|hr|manager|head\s+of\s+department)\b",
            ),
        ],
        "min_cues": 2,
    },

    "Academic Transcript": {
        "descriptions": [
            "official university academic transcript listing courses credits grades and semesters",
            "consolidated academic record of semester grades GPA and CGPA",
            "student academic transcript containing course codes credits and grade points",
        ],
        "cue_patterns": [
            (
                "transcript_title",
                r"\b(academic\s+transcript|official\s+transcript|"
                r"consolidated\s+transcript|transcript)\b",
            ),
            (
                "semester_record",
                r"\b(semester|trimester|academic\s+year)\b",
            ),
            (
                "gpa_cgpa",
                r"\b(cgpa|sgpa|gpa|grade\s+point)\b",
            ),
            (
                "credits_courses",
                r"\b(credits?|course\s+code|courses?)\b",
            ),
        ],
        "min_cues": 2,
    },

    "Marksheet": {
        "descriptions": [
            "examination marksheet or statement of marks showing subject wise marks obtained",
            "school examination result sheet with subjects marks grades and pass status",
            "board examination result containing roll number candidate name subject marks and result",
            "CBSE secondary school examination result statement showing theory practical total marks",
        ],
        "cue_patterns": [
            (
                "marksheet_title",
                r"\b(marksheet|mark\s+sheet|statement\s+of\s+marks|grade\s+sheet)\b",
            ),
            (
                "marks_obtained",
                r"\b(marks\s+obtained|max(?:imum)?\s+marks|total\s+marks|"
                r"theory|practical)\b",
            ),
            (
                "subject_result",
                r"\b(subject|sub\s+code|subject\s+code|roll\s+no|"
                r"roll\s+number|percentage|pass|result)\b",
            ),
            (
                "exam_board_context",
                r"\b(central\s+board\s+of\s+secondary\s+education|"
                r"cbse|secondary\s+school\s+examination|"
                r"board\s+examination|examination\s+result)\b",
            ),
        ],
        "min_cues": 2,
    },

    "Degree / Provisional Certificate": {
        "descriptions": [
            "university degree certificate or provisional degree certificate conferred upon graduation",
            "official graduation certificate confirming completion of bachelor or master degree",
        ],
        "cue_patterns": [
            (
                "degree_title",
                r"\b(degree\s+certificate|provisional\s+(?:degree\s+)?certificate|"
                r"bachelor\s+of|master\s+of)\b",
            ),
            (
                "conferral_phrase",
                r"\b(conferred|awarded\s+the\s+degree|admitted\s+to\s+the\s+degree|"
                r"completed\s+all\s+requirements)\b",
            ),
            (
                "university_seal",
                r"\b(university|chancellor|vice[\s-]+chancellor|registrar|convocation)\b",
            ),
        ],
        "min_cues": 2,
    },

    "Identity Proof": {
        "descriptions": [
            "identity proof document or identity card issued by a government university college employer or organisation",
            "government identity document such as Aadhaar passport driving licence voter ID or PAN card",
            "student identity card issued by a university college or educational institution containing student details",
            "employee identity card issued by an employer containing employee name designation photograph and organisation",
            "official identity card containing a person's name photograph unique identification number and issuing authority",
            "identity document containing personal details date of birth gender and an official identification number",
        ],
        "cue_patterns": [
            (
                "id_designation",
                r"\b(identity\s+card|id\s+card|identity\s+proof|"
                r"student\s+card|employee\s+card|"
                r"aadhaar|aadhar|uidai|passport|"
                r"driving\s+licen[cs]e|voter\s+id|"
                r"permanent\s+account\s+number|pan\s+card)\b",
            ),

            (
                "issuing_organisation",
                r"\b(government\s+of\s+india|bharat\s+sarkar|"
                r"unique\s+identification\s+authority|uidai|"
                r"university|college|institute|institution|"
                r"school|employer|organisation|organization|"
                r"company|srm)\b",
            ),

            (
                "identity_holder",
                r"\b(name|candidate\s+name|employee\s+name|"
                r"student\s+name|date\s+of\s+birth|dob|"
                r"year\s+of\s+birth|gender|male|female|"
                r"father'?s\s+name|photograph|photo)\b",
            ),

            (
                "identity_identifier",
                r"\b(registration\s*(?:no|number)|"
                r"register\s*(?:no|number)|"
                r"enrol(?:ment|lment)\s*(?:no|number)|"
                r"employee\s*(?:id|number|no)|"
                r"student\s*(?:id|number|no)|"
                r"id\s*(?:no|number)|"
                r"identification\s*(?:no|number)|"
                r"passport\s*(?:no|number)|"
                r"licen[cs]e\s*(?:no|number)|"
                r"aadhaar\s*(?:no|number))\b",
            ),

            (
                "academic_or_employment_identity",
                r"\b(student|faculty|employee|staff|"
                r"b\.?\s*tech|bachelor\s+of\s+technology|"
                r"programme|program|department|designation|"
                r"head|manager|engineer|"
                r"valid\s+from|valid\s+until|valid\s+to)\b",
            ),

            (
                "government_identity_context",
                r"\b(भारत\s*सरकार|जन्म\s*वर्ष|पुरुष|महिला|"
                r"आधार|भारतीय\s*विशिष्ट\s*पहचान)\b",
            ),
        ],

        "min_cues": 2,
        "strong_evidence_min_cues": 3,
    },

    "Experience / Internship Certificate": {
        "descriptions": [
            "work experience certificate or internship completion letter confirming tenure and role",
            "employer relieving or internship certificate stating employment period and designation",
            "official certificate confirming that a person worked for an organisation in a particular role",
        ],
        "cue_patterns": [
            (
                "experience_title",
                r"\b(experience\s+certificate|internship\s+(?:completion\s+)?certificate|"
                r"relieving\s+letter|service\s+certificate)\b",
            ),
            (
                "tenure_phrase",
                r"\b(worked\s+(?:with|as)|served\s+as|"
                r"completed\s+(?:his|her|their)?\s*internship|"
                r"duration\s+of\s+(?:employment|internship)|"
                r"employment\s+period)\b",
            ),
            (
                "role_context",
                r"\b(designation\s*[:=-]\s*\w+|intern|software\s+engineer|"
                r"employee|conduct\s+and\s+performance)\b",
            ),
            (
                "employer_context",
                r"\b(employer|company|organisation|organization|"
                r"corporation|working\s+with)\b",
            ),
        ],
        "min_cues": 2,
        # These two independent cues together provide strong category evidence
        # for a completion certificate even when the semantic score is just
        # below the general content threshold.
        "strong_evidence_cues": ["experience_title", "role_context"],
    },
}
