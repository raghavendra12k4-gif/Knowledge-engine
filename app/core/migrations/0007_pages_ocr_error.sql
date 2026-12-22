-- A3: track per-page OCR extraction errors so the review UI can show
-- pages that were scanned but yielded no usable text (not just low-confidence chunks).
ALTER TABLE pages ADD COLUMN ocr_error TEXT;
