-- HF Knowledge Hub — SQLite schema
-- All statements use IF NOT EXISTS for idempotency.
-- Run with: sqlite3 <path> < storage/schema.sql

PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- ── 1. ingested_documents ──────────────────────────────────────────────────
-- Tracks every document that has been ingested, keyed by (source_type, source_key).
-- On re-ingestion, content_hash and chunk_count are updated in-place.
CREATE TABLE IF NOT EXISTS ingested_documents (
    source_type  TEXT      NOT NULL,
    source_key   TEXT      NOT NULL,
    content_hash TEXT      NOT NULL,
    ingested_at  TIMESTAMP NOT NULL DEFAULT (datetime('now')),
    chunk_count  INTEGER   NOT NULL,
    PRIMARY KEY (source_type, source_key)
);

CREATE INDEX IF NOT EXISTS idx_ingested_documents_content_hash
    ON ingested_documents (content_hash);

-- ── 2. chunk_contexts ──────────────────────────────────────────────────────
-- Cache for Anthropic-style situating contexts generated at ingestion time.
-- Keyed by (content_hash, llm_model_version) so a model upgrade invalidates
-- old cached contexts without touching the ingested_documents table.
CREATE TABLE IF NOT EXISTS chunk_contexts (
    content_hash       TEXT      NOT NULL,
    llm_model_version  TEXT      NOT NULL,
    situating_context  TEXT      NOT NULL,
    generated_at       TIMESTAMP NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (content_hash, llm_model_version)
);

-- ── 3. traces ──────────────────────────────────────────────────────────────
-- Per-request structured traces (section 7.3 of the architecture doc).
-- spans is a JSON blob; CHECK constraint requires valid JSON on SQLite >= 3.38.
CREATE TABLE IF NOT EXISTS traces (
    query_id   TEXT      NOT NULL PRIMARY KEY,
    query      TEXT      NOT NULL,
    spans      TEXT      NOT NULL
                         CHECK (spans IS NULL OR json_valid(spans)),
    created_at TIMESTAMP NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_traces_created_at
    ON traces (created_at);

-- ── 4. query_log ───────────────────────────────────────────────────────────
-- Thumbs-up / thumbs-down feedback collected via /feedback endpoint.
CREATE TABLE IF NOT EXISTS query_log (
    id        INTEGER   NOT NULL PRIMARY KEY AUTOINCREMENT,
    query_id  TEXT      REFERENCES traces (query_id),
    rating    TEXT      NOT NULL CHECK (rating IN ('up', 'down')),
    comment   TEXT,
    logged_at TIMESTAMP NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_query_log_query_id
    ON query_log (query_id);

-- ── 5. etag_cache ──────────────────────────────────────────────────────────
-- ETag-based conditional GET cache for hf_api_ref re-ingestion (section 4.6).
-- Stores the last ETag seen for each URL so unchanged pages are skipped.
CREATE TABLE IF NOT EXISTS etag_cache (
    url        TEXT      NOT NULL PRIMARY KEY,
    etag       TEXT      NOT NULL,
    checked_at TIMESTAMP NOT NULL DEFAULT (datetime('now'))
);
