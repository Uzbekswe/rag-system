-- =====================================================================
-- HF Knowledge Hub — SQLite schema
--
-- One database file (./data/state.db), four tables. Authoritative spec:
--   * ingested_documents  — SYSTEM_ARCHITECTURE_UPDATED.md §4.9
--   * chunk_contexts      — §4.9 (contextual-retrieval cache, §4.8)
--   * traces              — §7.3 (per-request observability)
--   * query_log           — §8.5 (/feedback endpoint sink)
--
-- All statements are idempotent (`IF NOT EXISTS`) so this file can be
-- applied on every startup without migrations. When the schema changes,
-- bump a version constant in state_db.py and write a real migration —
-- do NOT silently edit this file in a way that breaks existing DBs.
--
-- Conventions:
--   * Timestamps: ISO-8601 UTC strings (TEXT). SQLite has no native
--     timestamp type; storing strings keeps Python-side `datetime`
--     roundtrips lossless and makes ad-hoc SQL readable.
--   * Booleans: 0 / 1 (INTEGER). SQLite has no native BOOLEAN; the
--     `BOOLEAN` keyword is accepted but stored as INTEGER affinity.
--   * Hashes: hex strings (TEXT). Lengths match the producing algorithm
--     (MD5 = 32 chars, SHA-256 truncated to 16 for chunk_id per §4.2).
-- =====================================================================


-- ---------------------------------------------------------------------
-- 1. ingested_documents  (§4.9 — Level 1 document-level dedup)
-- ---------------------------------------------------------------------
-- One row per (source_type, source_key). On re-ingestion:
--   * Same hash      → skip (already current).
--   * Different hash → delete old chunks from Chroma + BM25, then upsert.
-- The chunk_count column lets the startup consistency check (§4.12)
-- verify SUM(chunk_count) == chroma.collection.count() without scanning
-- the vector store.
CREATE TABLE IF NOT EXISTS ingested_documents (
    source_type   TEXT     NOT NULL,   -- 'docs'|'blog'|'paper'|'cookbook'|'api_ref'
    source_key    TEXT     NOT NULL,   -- URL | dataset row path | arxiv_id | notebook path
    content_hash  TEXT     NOT NULL,   -- MD5 of raw document text
    ingested_at   TEXT     NOT NULL,   -- ISO-8601 UTC
    chunk_count   INTEGER  NOT NULL,   -- chunks emitted by this document
    PRIMARY KEY (source_type, source_key)
);

-- Cheap reverse-lookup for "is this exact content already ingested under
-- any source_key?" — catches re-published / syndicated documents at the
-- document level (chunk-level near-dup is handled by simhash, §4.9 L3).
CREATE INDEX IF NOT EXISTS idx_ingested_documents_content_hash
    ON ingested_documents(content_hash);


-- ---------------------------------------------------------------------
-- 2. chunk_contexts  (§4.8 — contextual-retrieval LLM cache)
-- ---------------------------------------------------------------------
-- Re-ingesting an unchanged chunk should cost zero LLM calls. Keyed by
-- (content_hash, llm_model_version) so a model upgrade invalidates the
-- cache without dropping the table.
CREATE TABLE IF NOT EXISTS chunk_contexts (
    content_hash       TEXT  NOT NULL,   -- SHA-256 of chunk text
    llm_model_version  TEXT  NOT NULL,   -- e.g. 'gemini-1.5-flash-002'
    situating_context  TEXT  NOT NULL,   -- 1-2 sentence LLM-generated context
    generated_at       TEXT  NOT NULL,   -- ISO-8601 UTC
    PRIMARY KEY (content_hash, llm_model_version)
);


-- ---------------------------------------------------------------------
-- 3. traces  (§7.3 — per-request trace store)
-- ---------------------------------------------------------------------
-- One row per online request. The full span list lives in
-- full_trace_json (denormalized on purpose — traces are written once,
-- read whole; normalizing spans into a child table would add joins for
-- zero benefit at single-machine scale).
--
-- Hot columns (cache_hit, total_ms, query_class, citation_integrity,
-- answered) are denormalized OUT of full_trace_json so dashboards and
-- ad-hoc SQL don't have to json_extract() on every query.
CREATE TABLE IF NOT EXISTS traces (
    query_id            TEXT     PRIMARY KEY,    -- UUID generated at request entry
    received_at         TEXT     NOT NULL,       -- ISO-8601 UTC
    query_class         TEXT,                    -- from router (§5.2); NULL on cache hit
    cache_hit           INTEGER,                 -- 0 | 1
    total_ms            INTEGER,                 -- end-to-end latency
    citation_integrity  INTEGER,                 -- 0 | 1 (§6.4 post-hoc check)
    answered            INTEGER,                 -- 0 | 1 (§6.4 refusal-token check)
    full_trace_json     TEXT     NOT NULL        -- full span list, JSON-encoded
);

CREATE INDEX IF NOT EXISTS idx_traces_received_at
    ON traces(received_at);

CREATE INDEX IF NOT EXISTS idx_traces_query_class
    ON traces(query_class);


-- ---------------------------------------------------------------------
-- 4. query_log  (§8.5 — /feedback sink)
-- ---------------------------------------------------------------------
-- Append-only thumbs-up / thumbs-down log. Schema not specified in the
-- architecture beyond the FeedbackRequest pydantic model — design notes:
--   * Autoincrement id, not (query_id) PK: a user could legitimately
--     correct a previous rating (e.g. "down" then "up" after re-reading).
--     We keep the full history and let the app layer dedupe if needed.
--   * CHECK constraint enforces the {up, down} domain at the DB layer
--     so a buggy handler can never write garbage values (Rule 12).
--   * No FK to traces(query_id): the FastAPI handler validates the
--     query_id exists before insert; SQLite FK enforcement requires a
--     per-connection PRAGMA and adds no value here.
CREATE TABLE IF NOT EXISTS query_log (
    id          INTEGER  PRIMARY KEY AUTOINCREMENT,
    query_id    TEXT     NOT NULL,                       -- references traces(query_id) by convention
    rating      TEXT     NOT NULL CHECK (rating IN ('up','down')),
    comment     TEXT,                                    -- optional free text
    created_at  TEXT     NOT NULL                        -- ISO-8601 UTC
);

CREATE INDEX IF NOT EXISTS idx_query_log_query_id
    ON query_log(query_id);

CREATE INDEX IF NOT EXISTS idx_query_log_created_at
    ON query_log(created_at);
