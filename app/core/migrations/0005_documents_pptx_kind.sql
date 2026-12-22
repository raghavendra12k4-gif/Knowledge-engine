PRAGMA foreign_keys=OFF;

CREATE TABLE documents_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('note','pdf','docx','image','web','report','text','pptx')),
    title TEXT NOT NULL,
    path TEXT NOT NULL,
    source_url TEXT,
    file_hash TEXT,
    mime TEXT,
    size_bytes INTEGER,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','processing','ready','needs_review','failed')),
    error TEXT,
    ocr_quality REAL,
    language TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ingested_at TEXT
);

INSERT INTO documents_new SELECT * FROM documents;

DROP TABLE documents;

ALTER TABLE documents_new RENAME TO documents;

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_file_hash ON documents(file_hash) WHERE file_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_kind ON documents(kind);

PRAGMA foreign_keys=ON;
