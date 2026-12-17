"""Typed structures shared by document format handlers and validation."""

from typing import TypedDict


class PageExtraction(TypedDict):
    page_number: int
    method: str
    characters: int
    confidence: float | None
    status: str
    warning: str | None


class ExtractionResult(TypedDict):
    filename: str
    extension: str
    source_format: str
    method: str
    status: str
    success: bool
    readable: bool
    text: str
    characters: int
    word_count: int
    empty: bool
    page_count: int | None
    pages: list[PageExtraction]
    ocr_used: bool
    ocr_confidence: float | None
    warnings: list[str]
    error: str | None
