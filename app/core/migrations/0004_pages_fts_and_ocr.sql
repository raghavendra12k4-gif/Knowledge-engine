-- A3: OCR result cache keyed by image hash so each image is OCR'd once.
-- The OCRService reads/writes this table (or equivalent JSON files) to avoid
-- re-sending the same image to a (paid) vision provider.

CREATE TABLE IF NOT EXISTS ocr_cache (
    image_hash TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    language TEXT,
    mean_confidence REAL NOT NULL,
    lines TEXT NOT NULL,          -- JSON array of {text, bbox, confidence}
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ocr_cache_provider ON ocr_cache(provider);
