"""Local Tesseract OCR and lightweight image preprocessing."""

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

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


def _preprocess(image: Image.Image, *, upscale: bool = True) -> Image.Image:
    """Normalize contrast and grayscale; modestly enlarge small scans."""
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    if upscale and image.width < 1400:
        scale = min(2.0, 1400 / max(image.width, 1))
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def _load_image(path: Path, *, upscale: bool = True) -> Image.Image:
    try:
        with Image.open(path) as source:
            source.verify()
        with Image.open(path) as source:
            source.load()
            return _preprocess(source.convert("RGB"), upscale=upscale)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        logger.info("Image decoding failed for %s: %s", path.name, exc)
        raise UnreadableImageError("Image is corrupt or uses an unsupported encoding.") from exc


def _run_ocr(
    image: Image.Image,
    *,
    config: str | None = None,
    timeout: float = OCR_TIMEOUT_SECONDS,
) -> OCRResult:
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
        options = {
            "output_type": Output.DICT,
            "timeout": timeout,
        }
        if config:
            options["config"] = config
        data = pytesseract.image_to_data(image, **options)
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


def ocr_image(image: Image.Image) -> OCRResult:
    """Run the standard Tesseract pass on one image."""
    return _run_ocr(_preprocess(image))


def _meaningful_word_count(text: str) -> int:
    return len(re.findall(r"\b[A-Za-z]{3,}\b", text))


def _needs_alternate_pass(result: OCRResult) -> bool:
    return (
        not result.text.strip()
        or (
            len(result.text.strip()) < 160
            and (result.confidence is None or 25 <= result.confidence < 70)
        )
    )


def _prefer_alternate_result(
    original: OCRResult,
    alternate: OCRResult,
) -> bool:
    if not original.text.strip():
        return (
            bool(alternate.text.strip())
            and _meaningful_word_count(alternate.text) > 0
        )
    return (
        alternate.confidence is not None
        and alternate.confidence >= 40
        and _meaningful_word_count(alternate.text)
        >= _meaningful_word_count(original.text) + 4
    )


def retry_sparse_ocr(image: Image.Image, original: OCRResult) -> OCRResult:
    """Retry an in-memory OCR result once with sharpened PSM 6 settings."""
    if not _needs_alternate_pass(original):
        return original

    started_at = time.monotonic()
    remaining_timeout = OCR_TIMEOUT_SECONDS - (time.monotonic() - started_at)
    if remaining_timeout <= 0:
        return original

    try:
        alternate_image = _preprocess(image, upscale=False).filter(
            ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3)
        )
        alternate = _run_ocr(
            alternate_image,
            config="--psm 6",
            timeout=remaining_timeout,
        )
    except (
        OCRUnavailableError,
        OCRTimeoutError,
        OCRProcessingError,
        UnreadableImageError,
    ) as exc:
        logger.info("Alternate OCR pass failed: %s", exc)
        return original

    return alternate if _prefer_alternate_result(original, alternate) else original


def ocr_image_file(path: Path) -> OCRResult:
    """Decode, preprocess, and retry sparse image OCR with alternate settings."""
    image = _load_image(path, upscale=False)
    result = ocr_image(image)
    return retry_sparse_ocr(image, result)
