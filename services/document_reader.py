
from pathlib import Path

from services.text_extractor import extract_text


def read_document(file_path: str) -> dict:
    """
    Read a document and return extracted text and metadata.

    This function prepares document content for semantic matching.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Not a valid file: {path}"
        )

    text = extract_text(str(path))

    return {
        "filename": path.name,
        "extension": path.suffix.casefold(),
        "text": text,
        "characters": len(text),
        "empty": not bool(text.strip()),
    }
