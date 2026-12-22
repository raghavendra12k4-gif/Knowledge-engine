"""Vision-LLM OCR provider.

Handwriting / low-quality page OCR via a vision-capable language model.
The model returns per-line text, bounding boxes and a self-reported
confidence; unreadable regions are marked with `[?]`.

`llm_call(image_path, prompt) -> str` is injected so this provider stays
decoupled from any particular LLM client (the llm provider interface is built
in a later stage).  Results are cached by image hash at the service layer so
the same image is never sent to the vision model twice.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from base64 import b64encode
from collections.abc import Callable
from pathlib import Path

from app.providers.ocr.base import OCRLine, OCRProvider

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an OCR engine. Read the text in the image line by line.
Return a JSON array of line objects, each with:
- "text": the line's text (preserve reading order). If a region is unreadable, use "[?]".
- "bbox": [x0, y0, x1, y1] in pixels of the image.
- "confidence": your self-reported confidence 0.0-1.0.
Only output the JSON array, no markdown fences, no explanation.
"""


def _default_prompt() -> str:
    return _SYSTEM_PROMPT


def _parse_vision_response(raw: str, width: int, height: int) -> list[OCRLine]:
    """Parse the model's JSON response into OCRLine objects, tolerating noise."""
    text = raw.strip()
    # Strip accidental markdown fences.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract the first JSON array in the response.
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            logger.warning("Vision OCR returned unparseable response: %r", raw[:200])
            return [
                OCRLine(text="[?]", bbox=[0, 0, float(width), float(height)], confidence=0.0)
            ]
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            logger.warning("Vision OCR array extraction failed: %r", raw[:200])
            return [
                OCRLine(text="[?]", bbox=[0, 0, float(width), float(height)], confidence=0.0)
            ]

    lines: list[OCRLine] = []
    if not isinstance(data, list):
        data = [data]
    for item in data:
        if not isinstance(item, dict):
            continue
        t = str(item.get("text", "")).strip()
        bbox = item.get("bbox", [0, 0, width, height])
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))
        if len(bbox) == 4:
            bbox_f = [float(v) for v in bbox]
        else:
            bbox_f = [0.0, 0.0, float(width), float(height)]
        lines.append(OCRLine(text=t, bbox=bbox_f, confidence=conf))
    return lines


class VisionOCRProvider(OCRProvider):
    """Vision-language-model OCR for handwriting and poor-quality scans."""

    name = "vision"

    def __init__(
        self,
        llm_call: Callable[[Path, str], str],
        image_size: tuple[int, int] | None = None,
        prompt: str | None = None,
    ):
        self.llm_call = llm_call
        self._image_size = image_size
        self.prompt = prompt or _default_prompt()

    def read(self, image_path: Path, language: str | None = None) -> list[OCRLine]:
        image_path = Path(image_path)
        # The vision model sees the raw image; we only need dimensions for a
        # fallback bbox if the model omits them.  Lazily load PIL to avoid a
        # hard dependency at import time.
        from PIL import Image  # type: ignore

        with Image.open(image_path) as im:
            width, height = im.size
        prompt = self.prompt
        if language:
            prompt = f"{prompt}\nOCR language: {language}"
        raw = self.llm_call(image_path, prompt)
        return _parse_vision_response(raw, width, height)


class GeminiVisionOCRProvider(VisionOCRProvider):
    """Gemini REST adapter for handwriting OCR."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-2.5-flash",
        prompt: str | None = None,
        timeout_seconds: float = 60.0,
    ):
        if not api_key or api_key == "your_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is required when OCR vision is enabled")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        super().__init__(llm_call=self._call_gemini, prompt=prompt)

    def _call_gemini(self, image_path: Path, prompt: str) -> str:
        from PIL import Image

        with Image.open(image_path) as im:
            mime_type = Image.MIME.get(im.format or "", "image/png")
            image_bytes = image_path.read_bytes()

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": b64encode(image_bytes).decode("ascii"),
                            }
                        },
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(self.model, safe='')}:generateContent"
            f"?key={urllib.parse.quote(self.api_key, safe='')}"
        )
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Gemini vision OCR request failed: {exc}") from exc

        try:
            parts = response_data["candidates"][0]["content"]["parts"]
            text = next(part["text"] for part in parts if "text" in part)
        except (KeyError, IndexError, StopIteration, TypeError) as exc:
            raise RuntimeError("Gemini vision OCR returned no text") from exc
        return text
