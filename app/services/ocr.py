"""OCR service: tiered OCR with image-hash caching and confidence flagging.

Tiered approach (spec A3):
  1. Try cheap local OCR (tesseract) first.
  2. If mean line confidence is below threshold, fall back to the vision model.
  3. Results are cached by image hash so the same image is never sent to the
     vision model twice.

Chunks derived from OCR lines below the confidence threshold are flagged
(flagged=1) downstream so the review screen can surface them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.providers.ocr.base import OCRLine, OCRProvider, OCRResult, mean_confidence
from app.services.ingest import hash_file

DEFAULT_CONFIDENCE_THRESHOLD = 0.60
FLAGGED_CONFIDENCE = 0.0  # vision-marked unreadable ([?]) lines


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class OCRDecision:
    """Outcome of a single image OCR read."""

    result: OCRResult
    used_vision: bool
    from_cache: bool


class OCRService:
    def __init__(
        self,
        local_provider: OCRProvider,
        vision_provider: OCRProvider | None = None,
        *,
        cache_dir: Path | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        language: str | None = None,
    ):
        self.local_provider = local_provider
        self.vision_provider = vision_provider
        self.cache_dir = cache_dir or (settings.data_dir / "ocr_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.language = language

    # ------------------------------------------------------------------ cache
    def _cache_path(self, image_hash: str) -> Path:
        return self.cache_dir / f"{image_hash}.json"

    def _load_cache(self, image_hash: str) -> dict[str, Any] | None:
        path = self._cache_path(image_hash)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger = __import__("logging").getLogger(__name__)
            logger.warning("Corrupt OCR cache entry %s, ignoring", path)
            return None

    def _save_cache(self, image_hash: str, payload: dict[str, Any]) -> None:
        path = self._cache_path(image_hash)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    # ------------------------------------------------------------------ core
    def _image_hash(self, image_path: Path) -> str:
        return hash_file(image_path)

    def _lines_to_payload(self, lines: list[OCRLine]) -> list[dict[str, Any]]:
        return [
            {
                "text": line.text,
                "bbox": line.bbox,
                "confidence": line.confidence,
                "language": line.language,
                "meta": line.meta,
            }
            for line in lines
        ]

    def _payload_to_lines(self, payload: list[dict[str, Any]]) -> list[OCRLine]:
        return [
            OCRLine(
                text=item.get("text", ""),
                bbox=list(item.get("bbox", [0, 0, 0, 0])),
                confidence=float(item.get("confidence", 0.0)),
                language=item.get("language"),
                meta=item.get("meta", {}),
            )
            for item in payload
        ]

    def read(
        self,
        image_path: Path,
        *,
        language: str | None = None,
        force_vision: bool = False,
    ) -> OCRDecision:
        image_path = Path(image_path)
        image_hash = self._image_hash(image_path)
        lang = language or self.language

        # 1. Cache hit -> never re-OCR (and never re-send to vision).
        cached = self._load_cache(image_hash)
        if cached is not None:
            try:
                if cached.get("language") != lang:
                    cached = None
                else:
                    lines = self._payload_to_lines(cached["lines"])
                    provider = str(cached["provider"])
                    result = self._build_result(image_path, image_hash, lines, provider, cached)
                    return OCRDecision(
                        result=result,
                        used_vision=provider == "vision",
                        from_cache=True,
                    )
            except (KeyError, TypeError, ValueError):
                logger = __import__("logging").getLogger(__name__)
                logger.warning("Invalid OCR cache entry %s, ignoring", self._cache_path(image_hash))

        # 2. Tiered: local OCR first.
        local_lines = self.local_provider.read(image_path, language=lang)
        local_mean = mean_confidence(local_lines)

        used_vision = False
        chosen_lines = local_lines
        chosen_provider = self.local_provider.name

        if force_vision and self.vision_provider is not None:
            chosen_lines = self.vision_provider.read(image_path, language=lang)
            chosen_provider = self.vision_provider.name
            used_vision = True
        elif self.vision_provider is not None and local_mean < self.confidence_threshold:
            # Low confidence -> try vision model (paid once per image).
            vision_lines = self.vision_provider.read(image_path, language=lang)
            vision_mean = mean_confidence(vision_lines)
            # Only adopt vision if it improves confidence.
            if vision_mean >= local_mean:
                chosen_lines = vision_lines
                chosen_provider = self.vision_provider.name
                used_vision = True

        mean = mean_confidence(chosen_lines)
        result = self._build_result(image_path, image_hash, chosen_lines, chosen_provider, {
            "mean_confidence": mean,
            "language": lang,
        })

        # 3. Cache the chosen result (vision or local).
        self._save_cache(
            image_hash,
            {
                "provider": chosen_provider,
                "image_hash": image_hash,
                "language": lang,
                "mean_confidence": mean,
                "lines": self._lines_to_payload(chosen_lines),
                "created_at": _now(),
            },
        )
        return OCRDecision(result=result, used_vision=used_vision, from_cache=False)

    def _build_result(
        self,
        image_path: Path,
        image_hash: str,
        lines: list[OCRLine],
        provider: str,
        extra: dict[str, Any],
    ) -> OCRResult:
        return OCRResult(
            image_path=str(image_path),
            image_hash=image_hash,
            language=extra.get("language"),
            lines=lines,
            provider=provider,
            mean_confidence=float(extra.get("mean_confidence", mean_confidence(lines))),
            created_at=extra.get("created_at", _now()),
        )

    # ------------------------------------------------------------------ helpers
    def low_confidence_lines(self, lines: list[OCRLine]) -> list[OCRLine]:
        """Lines below the confidence threshold (candidates for review)."""
        return [line for line in lines if line.confidence < self.confidence_threshold]

    def has_unreadable(self, lines: list[OCRLine]) -> bool:
        return any("[?]" in line.text for line in lines)
