from services.semantic_match import match_document

test_files = [
    "motorola_CV.pdf",
    "Ramesh_Resume.pdf",
    "Academic_Record.pdf",
    "Semester_5_Marksheet.pdf",
    "No_Objection_Certificate.pdf",
    "random_document.pdf",
    "Jay_Biodata.docx",
    "College_Transcript.pdf",
    "MAY_Resume_Anshuman_Sharma_SRM.docx"
]

for filename in test_files:
    result = match_document(filename)

    print("\n-------------------------")
    print("File:", filename)
    print("Tokens:", result["tokens"])
    print("Detected:", result["detected_type"])
    print("Decision:", result["decision"])
    print("Score:", result["best_similarity"])