
from pathlib import Path
from services.text_extractor import extract_text


def read_document(file_path: str) -> dict:
    """
    Read a document and return its extracted text and metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = extract_text(str(path))

    return {
        "filename": path.name,
        "extension": path.suffix.lower(),
        "text": text,
        "characters": len(text),
        "empty": not bool(text.strip())
    }
