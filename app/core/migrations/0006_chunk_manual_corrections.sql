-- A3: preserve manual OCR corrections and their source.

ALTER TABLE chunks ADD COLUMN text_source TEXT NOT NULL DEFAULT 'native'
    CHECK (text_source IN ('native', 'ocr', 'vision', 'manual'));

CREATE INDEX IF NOT EXISTS idx_chunks_manual
    ON chunks(text_source) WHERE text_source = 'manual';
