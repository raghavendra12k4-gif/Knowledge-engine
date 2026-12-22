"""Tesseract OCR provider.

Printed-text OCR via pytesseract (`image_to_data`) with OpenCV preprocessing.

IMPORTANT: pytesseract is only a Python wrapper around the standalone tesseract
executable. It does not install, bundle, or locate the engine for you, so the
system binary must be installed separately. Otherwise the local OCR tier fails
and the OCR service falls back to the vision provider when one is configured
(or marks the document for review when it is not):

  Windows:  winget install UB-Mannheim.TesseractOCR
            (or the installer from https://github.com/UB-Mannheim/tesseract/wiki)
  macOS:    brew install tesseract
  Debian/Ubuntu: sudo apt-get install tesseract-ocr
  Fedora:   sudo dnf install tesseract

Verify with `tesseract --version`. For non-English text install the matching
language data (`tesseract-ocr-<lang>` on Debian/Ubuntu, or the installer's
language option) and check `tesseract --list-langs`; the default is `eng`.

Imports of pytesseract / cv2 are lazy so this module can be imported even when
the system tesseract binary is not installed (tests mock the provider).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.providers.ocr.base import OCRLine, OCRProvider

logger = logging.getLogger(__name__)


@dataclass
class TesseractConfig:
    psm: int = 3  # fully automatic page segmentation
    oem: int = 3  # default OCR engine mode
    language: str = "eng"
    # Treat confidences at or below this as uncertain (flagged downstream).
    min_confidence: float = 0.0


def _load_cv2():
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        return cv2, np
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise RuntimeError(
            "opencv-python-headless and numpy are required for Tesseract preprocessing"
        ) from exc


def _load_pytesseract():
    try:
        import pytesseract  # type: ignore
        return pytesseract
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise RuntimeError(
            "pytesseract is required for the Tesseract OCR provider"
        ) from exc


def _preprocess(image_path: Path, invert: bool = False):
    """Return a thresholded, denoised grayscale image ready for tesseract."""
    cv2, np = _load_cv2()
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"could not read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Optional dark-background inversion for slide screenshots / photos of boards.
    if invert:
        mean_val = float(np.mean(gray))
        if mean_val < 120:
            gray = cv2.bitwise_not(gray)

    # Denoise, then adaptive threshold.
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11
    )
    return thresh, img.shape[:2]  # (height, width)


def _deskew(image):
    """Best-effort deskew using the minimum-area rect of text pixels."""
    cv2, np = _load_cv2()
    coords = np.column_stack(np.where(image > 0))
    if coords.size == 0:
        return image, 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5:
        return image, 0.0
    (h, w) = image.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle


def _group_words_into_lines(data: dict) -> list[tuple[str, list[int], float]]:
    """Aggregate tesseract word data into lines.

    Returns list of (text, [x0,y0,x1,y1], confidence).
    """
    n_boxes = len(data["text"])
    lines: dict[tuple, dict[str, Any]] = {}
    for i in range(n_boxes):
        text = (data["text"][i] or "").strip()
        conf = float(data["conf"][i])
        if conf < 0:
            conf = 0.0
        if not text:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        entry = lines.setdefault(
            key,
            {"words": [], "xs": [], "ys": [], "confs": []},
        )
        entry["words"].append(text)
        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])
        entry["xs"].extend([x, x + w])
        entry["ys"].extend([y, y + h])
        entry["confs"].append(conf)

    out: list[tuple[str, list[int], float]] = []
    for entry in lines.values():
        if not entry["words"]:
            continue
        line_text = " ".join(entry["words"])
        bbox = [
            min(entry["xs"]),
            min(entry["ys"]),
            max(entry["xs"]),
            max(entry["ys"]),
        ]
        # Confidence: mean of word confidences, weighted toward certainty.
        conf = sum(entry["confs"]) / max(len(entry["confs"]), 1)
        out.append((line_text, bbox, conf / 100.0))
    return out


class TesseractOCRProvider(OCRProvider):
    """Printed-text OCR via tesseract with OpenCV preprocessing."""

    name = "tesseract"

    def __init__(self, config: TesseractConfig | None = None, invert: bool = False):
        self.config = config or TesseractConfig()
        self.invert = invert

    def read(self, image_path: Path, language: str | None = None) -> list[OCRLine]:
        image_path = Path(image_path)
        pytesseract = _load_pytesseract()

        processed, (height, width) = _preprocess(image_path, invert=self.invert)
        processed, _angle = _deskew(processed)

        lang = language or self.config.language
        custom_config = f"--psm {self.config.psm} --oem {self.config.oem}"
        data = pytesseract.image_to_data(
            processed, lang=lang, config=custom_config, output_type=pytesseract.Output.DICT
        )

        lines = _group_words_into_lines(data)
        result: list[OCRLine] = []
        for text, bbox, conf in lines:
            result.append(
                OCRLine(
                    text=text,
                    bbox=[float(v) for v in bbox],
                    confidence=max(0.0, min(1.0, conf)),
                    language=lang,
                )
            )
        return result
