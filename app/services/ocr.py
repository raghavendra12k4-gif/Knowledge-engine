"""OCR service: tiered OCR with image-hash caching and confidence flagging.

Tiered approach (spec A3):
  1. Try cheap local OCR (tesseract) first.
  2. If local OCR is unavailable/failing and vision is configured, use vision.
  3. If local OCR returns low-confidence text and vision is configured, try
     vision and keep it only when it is at least as confident.
  4. Results are cached by image hash so the same image is never sent to the
     vision model twice.  A cached result is only reused when the processing
     configuration that affects OCR output (language, confidence threshold,
     vision availability) is unchanged; a cached low-confidence local result
     is escalated to vision when vision becomes available later.

Chunks derived from OCR lines below the confidence threshold are flagged
(flagged=1) downstream so the review screen can surface them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.providers.ocr.base import OCRLine, OCRProvider, OCRResult, mean_confidence
from app.services.ingest import hash_file

DEFAULT_CONFIDENCE_THRESHOLD = 0.60
FLAGGED_CONFIDENCE = 0.0  # vision-marked unreadable ([?]) lines

logger = logging.getLogger(__name__)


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
        vision_model: str | None = None,
    ):
        self.local_provider = local_provider
        self.vision_provider = vision_provider
        self.cache_dir = cache_dir or (settings.data_dir / "ocr_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.language = language
        self.vision_model = vision_model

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
            logger.warning("Corrupt OCR cache entry %s, ignoring", path)
            return None

    def _save_cache(self, image_hash: str, payload: dict[str, Any]) -> None:
        path = self._cache_path(image_hash)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def _read_local(
        self, image_path: Path, lang: str | None
    ) -> tuple[list[OCRLine], Exception | None]:
        """Read with the local provider, capturing failure instead of aborting.

        Returns the lines (empty when the provider failed) and the exception so
        the caller can distinguish "local OCR unavailable/failed" from "local
        OCR returned low-quality text".
        """
        try:
            return self.local_provider.read(image_path, language=lang), None
        except Exception as exc:
            logger.warning("Local OCR (%s) failed: %s", self.local_provider.name, exc)
            return [], exc

    # ------------------------------------------------------------------ core
    def _image_hash(self, image_path: Path) -> str:
        return hash_file(image_path)

    def _config_snapshot(self, lang: str | None) -> dict[str, Any]:
        """Configuration that affects OCR output, used to validate cache entries.

        A cached entry is only reusable when this matches, so enabling vision
        (or changing language/threshold) invalidates stale local results.
        """
        return {
            "language": lang,
            "confidence_threshold": self.confidence_threshold,
            "vision_enabled": self.vision_provider is not None,
            "vision_model": self.vision_model,
        }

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

        # 1. Cache hit.  A cached entry is only reusable when the processing
        #    configuration that affects OCR output has not changed, and when it
        #    is not a low-confidence local result that is now eligible for
        #    vision escalation.
        cached = self._load_cache(image_hash)
        if cached is not None:
            try:
                snapshot = self._config_snapshot(lang)
                cached_config = cached.get("config", {})
                if cached.get("language") != lang or cached_config != snapshot:
                    # Config changed (e.g. vision was enabled) -> re-process.
                    cached = None
                else:
                    lines = self._payload_to_lines(cached["lines"])
                    provider = str(cached["provider"])
                    mean_conf = float(cached.get("mean_confidence", 0.0))
                    vision_considered = bool(cached.get("vision_considered", False))
                    if (
                        provider == self.local_provider.name
                        and mean_conf < self.confidence_threshold
                        and self.vision_provider is not None
                        and not vision_considered
                    ):
                        # Cached local OCR is low confidence and vision is now
                        # available: escalate instead of returning the stale result.
                        cached = None
                    else:
                        result = self._build_result(image_path, image_hash, lines, provider, cached)
                        return OCRDecision(
                            result=result,
                            used_vision=provider == "vision",
                            from_cache=True,
                        )
            except (KeyError, TypeError, ValueError):
                logger.warning("Invalid OCR cache entry %s, ignoring", self._cache_path(image_hash))

        # 2. Tiered: local OCR first.  If it fails (e.g. the tesseract binary is
        # not installed), do not abandon extraction: fall through to vision when
        # a vision provider is configured.
        local_lines, local_error = self._read_local(image_path, lang)
        local_mean = mean_confidence(local_lines)

        used_vision = False
        vision_considered = False
        chosen_lines = local_lines
        chosen_provider = self.local_provider.name

        if local_error is not None and self.vision_provider is None:
            # Nothing better available; preserve the original failure so callers
            # (and the review UI) can report why extraction is incomplete.
            raise local_error

        if force_vision and self.vision_provider is not None:
            vision_considered = True
            try:
                chosen_lines = self.vision_provider.read(image_path, language=lang)
            except Exception as exc:
                if local_error is not None:
                    raise RuntimeError(
                        f"Local OCR ({self.local_provider.name}) failed: {local_error}; "
                        f"vision OCR ({self.vision_provider.name}) failed: {exc}"
                    ) from exc
                raise
            chosen_provider = self.vision_provider.name
            used_vision = True
        elif self.vision_provider is not None and (
            local_error is not None or local_mean < self.confidence_threshold
        ):
            # No usable local text (or low confidence) -> try the vision model
            # (paid once per image, results cached below).
            vision_considered = True
            try:
                vision_lines = self.vision_provider.read(image_path, language=lang)
            except Exception as exc:
                if local_error is not None:
                    raise RuntimeError(
                        f"Local OCR ({self.local_provider.name}) failed: {local_error}; "
                        f"vision OCR ({self.vision_provider.name}) also failed: {exc}"
                    ) from exc
                raise

            vision_mean = mean_confidence(vision_lines)
            if local_error is not None:
                if not vision_lines:
                    raise RuntimeError(
                        f"Local OCR ({self.local_provider.name}) failed: {local_error}; "
                        f"vision OCR ({self.vision_provider.name}) returned no text"
                    )
                # There is no local baseline when local OCR failed, so accept
                # whatever the vision model produced (including "[?]" markers).
                chosen_lines = vision_lines
                chosen_provider = self.vision_provider.name
                used_vision = True
            elif vision_mean >= local_mean:
                # Only adopt vision if it improves confidence.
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
                "config": self._config_snapshot(lang),
                "vision_considered": vision_considered,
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
