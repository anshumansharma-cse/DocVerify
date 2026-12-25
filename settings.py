"""Environment-backed paths and OCR settings for local and server deployments."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).parent.resolve()
DATABASE_PATH = Path(
    os.getenv("DOCVERIFY_DATABASE_PATH", str(BASE_DIR / "test.db"))
).expanduser().resolve()
UPLOAD_DIR = Path(
    os.getenv("DOCVERIFY_UPLOAD_DIR", str(BASE_DIR / "storage" / "uploads"))
).expanduser().resolve()
VISUAL_MODEL_DIR = Path(
    os.getenv(
        "DOCVERIFY_VISUAL_MODEL_DIR",
        str(
            BASE_DIR
            / "experiments"
            / "siglip_vision_extraction"
            / "artifacts"
            / "vision_encoder"
        ),
    )
).expanduser().resolve()
API_URL = os.getenv("DOCVERIFY_API_URL", "http://127.0.0.1:8000").rstrip("/")
TESSERACT_CMD = os.getenv("DOCVERIFY_TESSERACT_CMD")
OCR_TIMEOUT_SECONDS = int(os.getenv("DOCVERIFY_OCR_TIMEOUT_SECONDS", "60"))
OCR_MIN_CONFIDENCE = float(os.getenv("DOCVERIFY_OCR_MIN_CONFIDENCE", "45"))
PDF_RENDER_SCALE = float(os.getenv("DOCVERIFY_PDF_RENDER_SCALE", "2"))

if OCR_TIMEOUT_SECONDS < 1:
    raise ValueError("DOCVERIFY_OCR_TIMEOUT_SECONDS must be at least 1.")
if not 0 <= OCR_MIN_CONFIDENCE <= 100:
    raise ValueError("DOCVERIFY_OCR_MIN_CONFIDENCE must be between 0 and 100.")
if PDF_RENDER_SCALE <= 0:
    raise ValueError("DOCVERIFY_PDF_RENDER_SCALE must be greater than 0.")
