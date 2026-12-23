-- A5 tracing: persistent record of RAG operations for observability and debugging.
-- Every ask turn writes one or more trace_events rows (query rewrite, retrieval,
-- generation, verification, errors) so the full path from question to answer can
-- be replayed later.  Trace records reference conversation/message/chunk ids but
-- never store API keys or full document text.

CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    operation TEXT NOT NULL,              -- e.g. rewrite, retrieve, generate, verify, error
    prompt_ref TEXT,                      -- e.g. rag.answer@1, rag.rewrite@1
    model TEXT,                           -- provider + model used
    duration_ms INTEGER,                  -- wall-clock duration of the operation
    tokens_in INTEGER,                    -- prompt/input tokens when available
    tokens_out INTEGER,                   -- completion/output tokens when available
    chunk_ids TEXT NOT NULL DEFAULT '[]', -- JSON list of retrieved chunk ids
    payload TEXT NOT NULL DEFAULT '{}',   -- JSON: operation-specific metadata
    error TEXT,                           -- error message when the operation failed
    at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trace_conversation ON trace_events(conversation_id, at);
CREATE INDEX IF NOT EXISTS idx_trace_operation ON trace_events(operation);
CREATE INDEX IF NOT EXISTS idx_trace_at ON trace_events(at);
