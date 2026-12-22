"""OCR provider interface.

Providers turn an image into lines of text with per-line bounding boxes and
confidence scores.  The contract (spec 5.1):

    OCR.read(image) -> lines[{text, bbox, confidence}]

bbox is [x0, y0, x1, y1] in pixel coordinates of the source image.
confidence is 0.0 (unreadable) to 1.0 (certain).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OCRLine:
    """One line of OCR output."""

    text: str
    bbox: list[float]
    confidence: float
    language: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OCRResult:
    """OCR output for a single image."""

    image_path: str
    image_hash: str
    language: str | None
    lines: list[OCRLine]
    provider: str
    mean_confidence: float
    created_at: str


class OCRProvider(ABC):
    """Abstract OCR provider.  Concrete providers handle a single image."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name (for caching / telemetry)."""

    @abstractmethod
    def read(self, image_path: Path, language: str | None = None) -> list[OCRLine]:
        """Return OCR lines for *image_path*."""


def mean_confidence(lines: list[OCRLine]) -> float:
    if not lines:
        return 0.0
    return sum(line.confidence for line in lines) / len(lines)
