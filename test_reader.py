
from services.document_reader import read_document

file_path = "storage/uploads/<test-file-name>>"

result = read_document(file_path)

print("Filename:", result["filename"])
print("Extension:", result["extension"])
print("Characters:", result["characters"])
print("Empty:", result["empty"])

print("\nExtracted content:\n")
print(result["text"][:2000])

