import time
from pathlib import Path

import pytest

from app.core.db import connect, run_migrations
from app.providers.ocr.base import OCRLine, OCRProvider
from app.providers.ocr.vision import _parse_vision_response
from app.services.chunk import Chunk
from app.services.chunks import (
    get_chunk,
    store_extraction,
    update_chunk_correction,
)
from app.services.extract import ExtractionResult
from app.services.ocr import OCRService


class _FakeProvider(OCRProvider):
    def __init__(
        self,
        name: str,
        lines: list[OCRLine],
        error: Exception | None = None,
    ):
        self._name = name
        self.lines = lines
        self.error = error
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def read(self, image_path: Path, language: str | None = None) -> list[OCRLine]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.lines


def test_tiered_ocr_uses_vision_once_and_caches(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [OCRLine(text="uncertain", bbox=[0, 0, 10, 10], confidence=0.2)],
    )
    vision = _FakeProvider(
        "vision",
        [OCRLine(text="handwriting", bbox=[0, 0, 10, 10], confidence=0.9)],
    )
    service = OCRService(
        local,
        vision,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )

    first = service.read(image)
    second = service.read(image)

    assert first.result.provider == "vision"
    assert second.from_cache
    assert second.result.provider == "vision"
    assert local.calls == 1
    assert vision.calls == 1


def test_local_ocr_unavailable_falls_back_to_vision(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [],
        error=RuntimeError("tesseract is not installed or not on PATH"),
    )
    vision = _FakeProvider(
        "vision",
        [OCRLine(text="handwriting", bbox=[0, 0, 10, 10], confidence=0.9)],
    )
    service = OCRService(
        local,
        vision,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )

    decision = service.read(image)

    assert decision.result.provider == "vision"
    assert decision.used_vision is True
    assert [line.text for line in decision.result.lines] == ["handwriting"]
    assert local.calls == 1
    assert vision.calls == 1

    cached = service.read(image)
    assert cached.from_cache
    assert cached.result.provider == "vision"
    assert vision.calls == 1


def test_real_tesseract_missing_binary_falls_back_to_vision(tmp_path):
    from unittest.mock import patch

    import pytesseract
    from PIL import Image

    from app.providers.ocr.tesseract import TesseractOCRProvider
    from app.providers.ocr.vision import VisionOCRProvider

    image = tmp_path / "page.png"
    Image.new("RGB", (80, 40), "white").save(image)

    local = TesseractOCRProvider()
    vision = VisionOCRProvider(
        llm_call=lambda path, prompt: '[{"text":"hello","bbox":[0,0,80,40],"confidence":0.9}]'
    )
    # pytesseract is only a wrapper; a missing binary surfaces as TesseractNotFoundError.
    with patch.object(
        pytesseract,
        "image_to_data",
        side_effect=pytesseract.TesseractNotFoundError(),
    ):
        service = OCRService(local, vision, cache_dir=tmp_path / "cache")
        decision = service.read(image)

    assert decision.result.provider == "vision"
    assert [line.text for line in decision.result.lines] == ["hello"]


def test_local_ocr_unavailable_without_vision_propagates(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [],
        error=RuntimeError("tesseract is not installed or not on PATH"),
    )
    service = OCRService(local, None, cache_dir=tmp_path / "cache")

    with pytest.raises(RuntimeError, match="not installed"):
        service.read(image)


def test_local_and_vision_failures_report_both(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider("tesseract", [], error=RuntimeError("local down"))
    vision = _FakeProvider("vision", [], error=RuntimeError("vision down"))
    service = OCRService(local, vision, cache_dir=tmp_path / "cache")

    with pytest.raises(RuntimeError, match="local down.*vision down"):
        service.read(image)


def test_vision_response_marks_unreadable_regions():
    lines = _parse_vision_response(
        '[{"text":"hello","bbox":[1,2,30,10],"confidence":0.8},'
        '{"text":"[?]","bbox":[1,12,30,20],"confidence":0.0}]',
        100,
        100,
    )
    assert [line.text for line in lines] == ["hello", "[?]"]
    assert [line.confidence for line in lines] == [0.8, 0.0]


def test_manual_correction_survives_reprocessing(tmp_path):
    conn = connect(tmp_path / "engine.db")
    run_migrations(conn)
    conn.execute(
        """INSERT INTO documents
           (kind, title, path, status, tags, created_at, updated_at)
           VALUES ('image', 'scan.png', '/tmp/scan.png', 'ready', '[]', 'now', 'now')"""
    )
    document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
    chunk = Chunk(
        ordinal=1,
        text="ocr text",
        heading_path=None,
        page_start=1,
        page_end=1,
        locator={"type": "image", "document_id": document_id, "bbox": [1, 2, 3, 4]},
        token_count=2,
        confidence=0.2,
        text_source="ocr",
    )
    result = ExtractionResult(chunks=[chunk], pages=[], status="needs_review")
    store_extraction(
        conn,
        document_id=document_id,
        title="scan.png",
        result=result,
        confidence_threshold=0.6,
    )
    chunk_id = conn.execute("SELECT id FROM chunks").fetchone()["id"]

    updated = update_chunk_correction(
        conn,
        document_id=document_id,
        chunk_id=chunk_id,
        text="manual correction",
    )
    assert updated["text_source"] == "manual"
    assert updated["flagged"] == 0

    store_extraction(
        conn,
        document_id=document_id,
        title="scan.png",
        result=result,
        confidence_threshold=0.6,
    )
    restored_chunk_id = conn.execute("SELECT id FROM chunks").fetchone()["id"]
    restored = get_chunk(conn, document_id, restored_chunk_id)
    assert restored is not None
    assert restored["text"] == "manual correction"
    assert restored["text_source"] == "manual"
    assert restored["flagged"] == 0
    conn.close()


def test_correction_api_marks_chunk_manual(client):
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("manual.md", b"original OCR text", "text/markdown")},
    )
    document_id = upload.json()["document"]["id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        document = client.get(f"/api/documents/{document_id}").json()
        if document["status"] == "ready":
            break
        time.sleep(0.1)
    else:
        raise AssertionError("document did not become ready")

    chunk_id = client.get(f"/api/documents/{document_id}/chunks").json()["chunks"][0]["id"]
    response = client.patch(
        f"/api/documents/{document_id}/chunks/{chunk_id}/correction",
        json={"text": "manual correction"},
    )
    assert response.status_code == 200
    assert response.json()["text_source"] == "manual"
    assert response.json()["flagged"] is False


def test_cache_invalidated_when_vision_becomes_available(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [OCRLine(text="poor local", bbox=[0, 0, 10, 10], confidence=0.2)],
    )
    vision = _FakeProvider(
        "vision",
        [OCRLine(text="clear vision", bbox=[0, 0, 10, 10], confidence=0.9)],
    )

    # Vision disabled: local result is cached.
    service_no_vision = OCRService(
        local,
        None,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )
    first = service_no_vision.read(image)
    assert first.result.provider == "tesseract"
    assert first.used_vision is False
    assert local.calls == 1
    assert vision.calls == 0

    # Same image re-processed with vision now enabled: stale local cache must be
    # invalidated and vision used instead.
    service_vision = OCRService(
        local,
        vision,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )
    second = service_vision.read(image)
    assert second.result.provider == "vision"
    assert second.used_vision is True
    assert second.from_cache is False
    assert [line.text for line in second.result.lines] == ["clear vision"]
    # Local re-ran once during escalation, then vision once.
    assert local.calls == 2
    assert vision.calls == 1

    # Subsequent read is served from cache and does not re-send to vision.
    third = service_vision.read(image)
    assert third.from_cache is True
    assert third.result.provider == "vision"
    assert vision.calls == 1


def test_low_confidence_local_cache_escalates_to_vision_when_enabled(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [OCRLine(text="uncertain", bbox=[0, 0, 10, 10], confidence=0.2)],
    )
    vision = _FakeProvider(
        "vision",
        [OCRLine(text="definite", bbox=[0, 0, 10, 10], confidence=0.95)],
    )
    service = OCRService(
        local,
        vision,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )

    first = service.read(image)
    assert first.result.provider == "vision"
    assert first.used_vision is True

    # Cached vision result is reused; no escalation loop.
    second = service.read(image)
    assert second.from_cache is True
    assert second.result.provider == "vision"
    assert local.calls == 1
    assert vision.calls == 1


def test_vision_tried_and_rejected_does_not_re_escalate(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider(
        "tesseract",
        [OCRLine(text="local better", bbox=[0, 0, 10, 10], confidence=0.5)],
    )
    vision = _FakeProvider(
        "vision",
        [OCRLine(text="vision worse", bbox=[0, 0, 10, 10], confidence=0.4)],
    )
    service = OCRService(
        local,
        vision,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )

    first = service.read(image)
    assert first.result.provider == "tesseract"
    assert first.used_vision is False
    # Vision was tried (local was below threshold) but did not improve.
    assert vision.calls == 1

    # Vision was considered and did not improve; cached local result is reused
    # without re-sending to vision.
    second = service.read(image)
    assert second.from_cache is True
    assert second.result.provider == "tesseract"
    assert local.calls == 1
    assert vision.calls == 1


def test_cache_invalidated_when_language_changes(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    local = _FakeProvider("tesseract", [OCRLine(text="eng", bbox=[0, 0, 10, 10], confidence=0.9)])
    service = OCRService(
        local,
        None,
        cache_dir=tmp_path / "cache",
        confidence_threshold=0.6,
        language="eng",
    )
    service.read(image)

    # Same image, different language -> cache miss and re-process.
    service.language = "deu"
    service.read(image)
    assert local.calls == 2
