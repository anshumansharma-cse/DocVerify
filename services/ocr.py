"""Local Tesseract OCR and lightweight image preprocessing."""

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from settings import OCR_TIMEOUT_SECONDS, TESSERACT_CMD

logger = logging.getLogger(__name__)


class OCRError(Exception):
    """Base error for local OCR failures."""


class OCRUnavailableError(OCRError):
    """Tesseract is missing or cannot be started."""


class OCRTimeoutError(OCRError):
    """OCR exceeded its configured per-image timeout."""


class OCRProcessingError(OCRError):
    """Tesseract failed while processing a readable image."""


class UnreadableImageError(OCRError):
    """Image bytes could not be decoded safely."""


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float | None
    word_confidences: tuple[float, ...]


def _preprocess(image: Image.Image) -> Image.Image:
    """Normalize contrast and grayscale; modestly enlarge small scans."""
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    if image.width < 1400:
        scale = min(2.0, 1400 / max(image.width, 1))
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def _load_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as source:
            source.verify()
        with Image.open(path) as source:
            source.load()
            return _preprocess(source.convert("RGB"))
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        logger.info("Image decoding failed for %s: %s", path.name, exc)
        raise UnreadableImageError("Image is corrupt or uses an unsupported encoding.") from exc


def ocr_image(image: Image.Image) -> OCRResult:
    """Run Tesseract and return text with its raw mean word confidence."""
    try:
        import pytesseract
        from pytesseract import Output
        from pytesseract import TesseractError, TesseractNotFoundError
    except ImportError as exc:
        raise OCRUnavailableError("The Python OCR adapter is not installed.") from exc

    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

    try:
        data = pytesseract.image_to_data(
            image,
            output_type=Output.DICT,
            timeout=OCR_TIMEOUT_SECONDS,
        )
    except TesseractNotFoundError as exc:
        raise OCRUnavailableError("Tesseract OCR is not installed or configured.") from exc
    except RuntimeError as exc:
        if "timeout" in str(exc).casefold():
            raise OCRTimeoutError("Tesseract OCR exceeded its time limit.") from exc
        raise OCRProcessingError("Tesseract OCR could not process the image.") from exc
    except TesseractError as exc:
        raise OCRProcessingError("Tesseract OCR could not process the image.") from exc
    except OSError as exc:
        raise OCRUnavailableError("Tesseract OCR could not be started.") from exc

    words: list[str] = []
    confidences: list[float] = []
    line_ids: list[tuple[int, int, int]] = []
    for index, raw_word in enumerate(data.get("text", [])):
        word = str(raw_word).strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][index])
        except (IndexError, KeyError, TypeError, ValueError):
            confidence = -1
        words.append(word)
        line_ids.append((
            int(data.get("block_num", [0] * len(data["text"]))[index]),
            int(data.get("par_num", [0] * len(data["text"]))[index]),
            int(data.get("line_num", [0] * len(data["text"]))[index]),
        ))
        if confidence >= 0:
            confidences.append(confidence)

    lines: list[str] = []
    current_line: tuple[int, int, int] | None = None
    for line_id, word in zip(line_ids, words):
        if line_id != current_line:
            lines.append(word)
            current_line = line_id
        else:
            lines[-1] += f" {word}"

    return OCRResult(
        text="\n".join(lines).strip(),
        confidence=(
            round(sum(confidences) / len(confidences), 2)
            if confidences
            else None
        ),
        word_confidences=tuple(confidences),
    )


def ocr_image_file(path: Path) -> OCRResult:
    """Decode and preprocess one PNG/JPEG image before OCR."""
    return ocr_image(_load_image(path))
