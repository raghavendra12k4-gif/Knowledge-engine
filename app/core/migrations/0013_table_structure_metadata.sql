-- Preserve the original extracted grid and extraction uncertainty alongside
-- the logical cells used for deterministic table retrieval.
ALTER TABLE document_tables ADD COLUMN raw_rows TEXT;
ALTER TABLE document_tables ADD COLUMN warnings TEXT;
ALTER TABLE document_tables ADD COLUMN flagged INTEGER NOT NULL DEFAULT 0
    CHECK (flagged IN (0, 1));
