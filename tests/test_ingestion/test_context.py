"""Tests for ingestion.context — §4.8 real implementation (4.5c).

No real LLM calls. get_backend() is patched to return a mock backend
whose generate_contexts() is fully controlled.

Each test pins one contract with a Rule-9 docstring.
"""
from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from config import settings
from ingestion.context import _model_version, enrich, enrich_chunks
from ingestion.dedup import chunk_hash
from storage import state_db


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #

@pytest.fixture
def db_conn(tmp_path):
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)
    with state_db.get_conn(db_path) as conn:
        yield conn


@pytest.fixture
def disabled(monkeypatch):
    """CONTEXTUAL_RETRIEVAL_ENABLED=False — pass-through path."""
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", False)


@pytest.fixture
def enabled(monkeypatch):
    """Enable contextual retrieval with fixed LLM + backend names."""
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", True)
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_LLM", "test-llm")
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_BACKEND", "vessl_batch")
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE", 0.05)


@pytest.fixture
def mock_backend():
    """A mock ContextBackend whose generate_contexts can be configured per test."""
    backend = MagicMock()
    backend.generate_contexts.return_value = []
    return backend


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

def _put(conn, chunk_text, ctx, monkeypatch_settings=None):
    """Pre-populate the cache for a given chunk text."""
    state_db.put_chunk_context(
        conn,
        content_hash=chunk_hash(chunk_text),
        llm_model_version=_model_version(),
        situating_context=ctx,
    )


# ===================================================================== #
# Flag OFF — disabled path
# ===================================================================== #

def test_disabled_returns_chunks_unchanged(disabled, db_conn):
    """When the flag is off, enrich_chunks is a pure pass-through.
    Loaders rely on this for local dev / CI where no LLM backend exists.
    Any prepend here would silently change what embedder sees.
    """
    chunks = ["chunk one", "chunk two"]
    result = enrich_chunks(chunks, "full doc", db_conn, [chunk_hash(c) for c in chunks])
    assert result == chunks


def test_disabled_does_not_call_backend(disabled, db_conn):
    """Stub path must never touch the backend. The whole point of the
    flag is zero LLM cost — a backend call per chunk negates that.
    """
    with patch("ingestion.context.get_backend") as mock_gb:
        enrich_chunks(["c"], "doc", db_conn, [chunk_hash("c")])
    mock_gb.assert_not_called()


def test_disabled_does_not_touch_cache(disabled, db_conn):
    """Stub path must not read or write SQLite. Cache reads add latency
    proportional to the corpus size with zero benefit when disabled.
    """
    with patch("ingestion.context.get_chunk_context") as mock_get:
        enrich_chunks(["c"], "doc", db_conn, [chunk_hash("c")])
    mock_get.assert_not_called()


# ===================================================================== #
# Cache HIT — no backend call
# ===================================================================== #

def test_cache_hit_prepends_context_and_skips_backend(enabled, db_conn, mock_backend):
    """§4.8: enriched text = f'{situating_context}\n\n{chunk}'.
    A cache hit must use the cached context without calling the backend.
    Backend calls cost money; wasting them on already-cached chunks is a
    direct cost regression.
    """
    _put(db_conn, "my chunk", "This chunk discusses BERT.")
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(["my chunk"], "doc", db_conn, [chunk_hash("my chunk")])
    mock_backend.generate_contexts.assert_not_called()
    assert result == ["This chunk discusses BERT.\n\nmy chunk"]


def test_all_cache_hits_returns_immediately_without_backend(enabled, db_conn, mock_backend):
    """When every chunk hits the cache, no backend instantiation should
    occur. get_backend() is expensive (creates a new LLM instance for
    VESSL); calling it unnecessarily wastes startup time.
    """
    chunks = ["alpha", "beta", "gamma"]
    for c in chunks:
        _put(db_conn, c, f"context for {c}")
    with patch("ingestion.context.get_backend") as mock_gb:
        result = enrich_chunks(chunks, "doc", db_conn, [chunk_hash(c) for c in chunks])
    mock_gb.assert_not_called()
    assert result == [f"context for {c}\n\n{c}" for c in chunks]


# ===================================================================== #
# Cache MISS — backend called, result stored
# ===================================================================== #

def test_cache_miss_calls_backend_and_stores_context(enabled, db_conn, mock_backend):
    """On a cache miss, the backend must be called and the result stored
    in SQLite so subsequent runs are cache hits. If storage is skipped,
    every re-ingestion pays LLM costs for the same chunks.
    """
    mock_backend.generate_contexts.return_value = ["situating context for c"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(["c"], "doc", db_conn, [chunk_hash("c")])
    assert result == ["situating context for c\n\nc"]

    # Verify stored in cache.
    stored = state_db.get_chunk_context(
        db_conn, content_hash=chunk_hash("c"), llm_model_version=_model_version()
    )
    assert stored == "situating context for c"


def test_cache_miss_passes_correct_prompt_to_backend(enabled, db_conn, mock_backend):
    """The §4.8 prompt must include the full_document (truncated to 8000)
    and the chunk. A malformed prompt produces low-quality context, directly
    hurting retrieval F1 for the enriched source.
    """
    mock_backend.generate_contexts.return_value = ["ctx"]
    doc = "This is the full document text."
    chunk = "relevant chunk"
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        enrich_chunks([chunk], doc, db_conn, [chunk_hash(chunk)])

    prompt = mock_backend.generate_contexts.call_args[0][0][0]
    assert "<document>" in prompt
    assert doc in prompt
    assert f"<chunk>{chunk}</chunk>" in prompt


def test_full_document_truncated_to_8000_chars_in_prompt(enabled, db_conn, mock_backend):
    """full_document is truncated to 8000 chars in the prompt. Sending
    the whole document for a 100k-char paper would blow the token budget
    and cause the backend to error or silently truncate the context.
    """
    mock_backend.generate_contexts.return_value = ["ctx"]
    long_doc = "x" * 20_000
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        enrich_chunks(["chunk"], long_doc, db_conn, [chunk_hash("chunk")])

    prompt = mock_backend.generate_contexts.call_args[0][0][0]
    # The 20k-char doc should be truncated to 8000 chars. Template overhead
    # (<document> tags + instruction text) adds ~250 chars — check the doc
    # portion directly rather than the total prompt length.
    assert "x" * 8_001 not in prompt, "full_document was not truncated to 8000 chars"
    assert "x" * 8_000 in prompt, "full_document was truncated too aggressively"


# ===================================================================== #
# Mixed batch (2 hits, 3 misses)
# ===================================================================== #

def test_mixed_batch_backend_called_with_only_cache_misses(enabled, db_conn, mock_backend):
    """With 5 chunks (2 hits, 3 misses), the backend must receive exactly
    3 prompts — not 5. Sending cached chunks to the backend wastes quota
    and breaks the §4.8 cost model.
    """
    chunks = [f"chunk{i}" for i in range(5)]
    hashes = [chunk_hash(c) for c in chunks]

    # Pre-cache chunks 0 and 2.
    _put(db_conn, chunks[0], "ctx0")
    _put(db_conn, chunks[2], "ctx2")

    mock_backend.generate_contexts.return_value = ["new1", "new3", "new4"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(chunks, "doc", db_conn, hashes)

    mock_backend.generate_contexts.assert_called_once()
    prompts_sent = mock_backend.generate_contexts.call_args[0][0]
    assert len(prompts_sent) == 3


def test_mixed_batch_results_merged_in_correct_order(enabled, db_conn, mock_backend):
    """Cache hits and new backend results must be merged in original chunk
    order. Out-of-order merging means chunk[0] gets chunk[2]'s context —
    a silent, undetectable retrieval quality regression.
    """
    chunks = [f"chunk{i}" for i in range(5)]
    hashes = [chunk_hash(c) for c in chunks]
    _put(db_conn, chunks[0], "ctx0")
    _put(db_conn, chunks[2], "ctx2")
    mock_backend.generate_contexts.return_value = ["new1", "new3", "new4"]

    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(chunks, "doc", db_conn, hashes)

    assert result[0] == "ctx0\n\nchunk0"
    assert result[1] == "new1\n\nchunk1"
    assert result[2] == "ctx2\n\nchunk2"
    assert result[3] == "new3\n\nchunk3"
    assert result[4] == "new4\n\nchunk4"


# ===================================================================== #
# Failure handling
# ===================================================================== #

def test_backend_exception_falls_back_to_original_chunk(enabled, db_conn, mock_backend, monkeypatch):
    """If the backend raises for a subset of chunks, those chunks fall back
    to their original text (no prepend), while chunks served from cache are
    enriched normally. Silently producing `has_situating_context=True` for
    un-enriched chunks would pollute evaluation metrics.

    Setup: 100 chunks, 99 cached → only 1 reaches the backend → backend
    fails → 1/100 = 1% failure rate (below 5% threshold → no RuntimeError).
    The 1 failed chunk returns as-is; the 99 cached chunks are enriched.
    """
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE", 0.05)
    chunks = [f"c{i}" for i in range(100)]
    hashes = [chunk_hash(c) for c in chunks]
    # Pre-cache all but the last chunk.
    for c in chunks[:99]:
        _put(db_conn, c, f"ctx_for_{c}")
    # Backend raises for the one cache-miss chunk.
    mock_backend.generate_contexts.side_effect = RuntimeError("VESSL crashed")
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(chunks, "doc", db_conn, hashes)
    # 99 cached chunks are enriched; the 1 failed chunk is original.
    for i in range(99):
        assert result[i] == f"ctx_for_{chunks[i]}\n\n{chunks[i]}"
    assert result[99] == chunks[99]   # failed → original, no prepend


def test_failure_rate_above_threshold_raises(enabled, db_conn, mock_backend):
    """If failure rate > 5%, RuntimeError must be raised. Silent partial
    enrichment would mean some chunks embed with context, others without,
    making retrieval quality non-deterministic and hard to diagnose.
    """
    # 10 chunks, all cache misses, backend raises → 100% failure → > 5%
    chunks = [f"c{i}" for i in range(10)]
    mock_backend.generate_contexts.side_effect = RuntimeError("timeout")
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        with pytest.raises(RuntimeError, match="failure rate"):
            enrich_chunks(chunks, "doc", db_conn, [chunk_hash(c) for c in chunks])


def test_failure_rate_at_or_below_threshold_does_not_raise(enabled, db_conn, mock_backend, monkeypatch):
    """Failure rate ≤ 5% must NOT raise — partial enrichment is
    acceptable when the failure rate is within tolerance. Raising here
    would halt a 10k-chunk ingestion run for a single flaky API call.
    """
    # 100 chunks: 95 cached (no backend call), 5 miss — backend returns empty
    # for those 5. 5/100 = 5% = threshold → should NOT raise (strictly >5%).
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE", 0.05)
    chunks = [f"c{i}" for i in range(100)]
    hashes = [chunk_hash(c) for c in chunks]
    # Cache 95 chunks (indices 0-94)
    for c in chunks[:95]:
        _put(db_conn, c, "cached_ctx")
    # Backend raises for the 5 cache misses
    mock_backend.generate_contexts.side_effect = RuntimeError("5 fail")
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(chunks, "doc", db_conn, hashes)
    # Should return 100 results without raising.
    assert len(result) == 100
    # Cache-hit chunks are enriched, failed chunks are original.
    assert all("cached_ctx" in result[i] for i in range(95))
    assert all(result[i] == chunks[i] for i in range(95, 100))


# ===================================================================== #
# Cache key format
# ===================================================================== #

def test_model_version_format_is_llm_at_backend(enabled, monkeypatch):
    """Cache key must be '{LLM}@{BACKEND}'. Changing the format without
    migration invalidates all existing cached contexts, forcing a full
    re-enrichment pass on the next ingestion — a surprise O(corpus) cost.
    """
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_LLM", "qwen2.5-7b")
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_BACKEND", "vessl_batch")
    assert _model_version() == "qwen2.5-7b@vessl_batch"


def test_model_version_change_invalidates_cache(enabled, db_conn, mock_backend, monkeypatch):
    """Switching LLM or backend must miss the cache — old contexts from a
    different model/backend are irrelevant (possibly lower quality) and
    must not be served as if they came from the new configuration.
    """
    # Cache a context under the enabled fixture's model version.
    _put(db_conn, "chunk", "old_ctx")

    # Change the backend to a different name → different model_version key.
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_BACKEND", "gemini")
    mock_backend.generate_contexts.return_value = ["new_ctx"]

    with patch("ingestion.context.get_backend", return_value=mock_backend):
        result = enrich_chunks(["chunk"], "doc", db_conn, [chunk_hash("chunk")])

    # Cache miss: backend was called, new context used (not old_ctx).
    mock_backend.generate_contexts.assert_called_once()
    assert result == ["new_ctx\n\nchunk"]


# ===================================================================== #
# High-value source warning
# ===================================================================== #

def test_high_value_source_non_gemini_logs_warning(enabled, db_conn, mock_backend, caplog):
    """source_type in {'paper', 'api_ref'} with a non-Gemini backend must
    log a WARNING. Without the warning, operators won't know they're
    running an inferior backend for the sources that benefit most from
    high-quality context.
    """
    mock_backend.generate_contexts.return_value = ["ctx"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        with caplog.at_level(logging.WARNING, logger="ingestion.context"):
            enrich_chunks(["chunk"], "doc", db_conn, [chunk_hash("chunk")],
                          source_type="paper")
    assert any("paper" in r.message for r in caplog.records)
    assert any("vessl_batch" in r.message for r in caplog.records)


def test_gemini_backend_no_warning_for_high_value_source(enabled, db_conn, mock_backend, monkeypatch, caplog):
    """Gemini backend + high-value source = no warning. The warning only
    fires for non-Gemini backends — Gemini IS the recommended backend for
    paper and api_ref.
    """
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_BACKEND", "gemini")
    mock_backend.generate_contexts.return_value = ["ctx"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        with caplog.at_level(logging.WARNING, logger="ingestion.context"):
            enrich_chunks(["chunk"], "doc", db_conn, [chunk_hash("chunk")],
                          source_type="paper")
    assert not any("paper" in r.message for r in caplog.records)


def test_low_value_source_no_warning(enabled, db_conn, mock_backend, caplog):
    """source_type='docs' or 'blog' must not trigger the high-value-source
    warning even with a non-Gemini backend — the warning would be noisy
    and irrelevant for low-stakes sources.
    """
    mock_backend.generate_contexts.return_value = ["ctx"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        with caplog.at_level(logging.WARNING, logger="ingestion.context"):
            enrich_chunks(["chunk"], "doc", db_conn, [chunk_hash("chunk")],
                          source_type="docs")
    warning_msgs = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert not warning_msgs


# ===================================================================== #
# Per-chunk enrich() backward-compat wrapper
# ===================================================================== #

def test_enrich_wrapper_disabled_returns_tuple(disabled, db_conn):
    """enrich() must still return (text, bool) when disabled.
    All 5 loaders unpack this tuple; breaking it would crash ingestion
    on the next restart even before the first LLM call.
    """
    text, was_enriched = enrich("chunk", "doc", conn=db_conn)
    assert text == "chunk"
    assert was_enriched is False


def test_enrich_wrapper_enabled_cache_hit(enabled, db_conn, mock_backend):
    """enrich() with a cache hit must return (enriched_text, True).
    was_enriched=True is written to ChunkMetadata.has_situating_context;
    if it's wrong, the §4.8 metric becomes meaningless.
    """
    _put(db_conn, "c", "the context")
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        text, was_enriched = enrich("c", "doc", conn=db_conn)
    assert text == "the context\n\nc"
    assert was_enriched is True


def test_enrich_wrapper_enabled_cache_miss_calls_backend(enabled, db_conn, mock_backend):
    """enrich() on a cache miss must call the backend and return (enriched, True)."""
    mock_backend.generate_contexts.return_value = ["generated ctx"]
    with patch("ingestion.context.get_backend", return_value=mock_backend):
        text, was_enriched = enrich("chunk", "doc", conn=db_conn)
    assert text == "generated ctx\n\nchunk"
    assert was_enriched is True
