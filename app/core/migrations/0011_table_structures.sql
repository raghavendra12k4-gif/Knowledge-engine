-- Persist extracted table structure alongside the existing chunks.
-- document_tables is the table header/metadata; table_cells stores one row per
-- logical cell.  Merged cells keep their span on a single row instead of being
-- duplicated, so value + row_span/col_span describe the full region.
--
-- chunks.kind preserves the Block kind (paragraph/code/table/heading) through
-- chunking, and chunks.table_id links atomic table chunks back to their table.

CREATE TABLE IF NOT EXISTS document_tables (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL DEFAULT 0,
    table_index INTEGER NOT NULL DEFAULT 0,
    title TEXT,
    locator TEXT NOT NULL,
    header_rows INTEGER NOT NULL DEFAULT 1,
    row_count INTEGER NOT NULL DEFAULT 0,
    column_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(document_id, page_number, table_index)
);

CREATE INDEX IF NOT EXISTS idx_document_tables_document
    ON document_tables(document_id, page_number, table_index);

CREATE TABLE IF NOT EXISTS table_cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_id INTEGER NOT NULL REFERENCES document_tables(id) ON DELETE CASCADE,
    row_index INTEGER NOT NULL,
    column_index INTEGER NOT NULL,
    row_label TEXT,
    column_header TEXT,
    value TEXT NOT NULL DEFAULT '',
    is_header INTEGER NOT NULL DEFAULT 0 CHECK (is_header IN (0, 1)),
    header_level INTEGER NOT NULL DEFAULT 0,
    row_span INTEGER NOT NULL DEFAULT 1,
    col_span INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    UNIQUE(table_id, row_index, column_index)
);

CREATE INDEX IF NOT EXISTS idx_table_cells_table
    ON table_cells(table_id, row_index, column_index);
CREATE INDEX IF NOT EXISTS idx_table_cells_value ON table_cells(value);
CREATE INDEX IF NOT EXISTS idx_table_cells_column_header ON table_cells(column_header);

ALTER TABLE chunks ADD COLUMN kind TEXT NOT NULL DEFAULT 'paragraph'
    CHECK (kind IN ('paragraph', 'code', 'table', 'heading'));
ALTER TABLE chunks ADD COLUMN table_id INTEGER
    REFERENCES document_tables(id) ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS idx_chunks_table ON chunks(table_id);