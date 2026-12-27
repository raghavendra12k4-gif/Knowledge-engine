-- A6: notes are first-class Markdown documents stored as .md files in
-- data/notes/ (also mirrored in documents.kind='note') plus a notes row with
-- the editable content. note_links records parsed [[wikilinks]] so backlinks
-- are a lookup instead of re-scanning every note on each request.

CREATE TABLE IF NOT EXISTS notes (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notes_updated_at ON notes(updated_at DESC);

CREATE TABLE IF NOT EXISTS note_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    -- NULL when the target note/document does not exist yet (create-on-click).
    target_document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    target_title TEXT NOT NULL,
    raw_target TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (source_document_id, line_start, line_end, raw_target)
);

CREATE INDEX IF NOT EXISTS idx_note_links_source ON note_links(source_document_id);
CREATE INDEX IF NOT EXISTS idx_note_links_target ON note_links(target_document_id);
CREATE INDEX IF NOT EXISTS idx_note_links_unresolved
    ON note_links(target_document_id) WHERE target_document_id IS NULL;