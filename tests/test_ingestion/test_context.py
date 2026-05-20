"""Tests for ingestion.context — §4.8 enrichment stub.

Two paths covered:
  * Flag OFF (Phase 4a–4h default): pass-through, no DB touch.
  * Flag ON: cache hit prepends; cache miss raises NotImplementedError.

Uses a real SQLite tmp_path DB so the cache lookups exercise the real
state_db helpers — only the LLM-backend call site (which doesn't exist
yet) is what's stubbed via NotImplementedError.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from config import settings
from ingestion.context import enrich
from ingestion.dedup import chunk_hash
from storage import state_db


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest.fixture
def db_conn(tmp_path):
    """Fresh SQLite with schema applied — same pattern as test_state_db."""
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)
    with state_db.get_conn(db_path) as conn:
        yield conn


@pytest.fixture
def disabled(monkeypatch):
    """CONTEXTUAL_RETRIEVAL_ENABLED=False — the stub path."""
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", False)


@pytest.fixture
def enabled(monkeypatch):
    """CONTEXTUAL_RETRIEVAL_ENABLED=True with a fixed test model name."""
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", True)
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_LLM", "test-model-v1")


# ===================================================================== #
# Flag OFF — stub path
# ===================================================================== #
def test_disabled_returns_input_unchanged_and_signals_not_enriched(
    disabled, db_conn
):
    """When the flag is off, `enrich` is a pure pass-through. If we ever
    silently prepend something here, the embedding/citation contract
    breaks: chunks would be embedded with text the loader didn't supply.
    """
    text, was_enriched = enrich("my chunk text", "full doc text", conn=db_conn)
    assert text == "my chunk text"
    assert was_enriched is False


def test_disabled_skips_cache_lookup_entirely(disabled, db_conn):
    """Stub path must not query SQLite. The whole point of the flag is
    to make ingestion cheap when contextual retrieval is off; a needless
    cache lookup per chunk negates that.
    """
    with patch("ingestion.context.get_chunk_context") as mock_get:
        enrich("any chunk", "any doc", conn=db_conn)
    mock_get.assert_not_called()


# ===================================================================== #
# Flag ON — cache HIT path
# ===================================================================== #
def test_enabled_cache_hit_prepends_context_and_signals_enriched(
    enabled, db_conn
):
    """§4.8: `contextualized_text = situating_context + "\\n\\n" + chunk_text`.
    Cache hit returns exactly this shape. Drift here (e.g. wrong
    separator) silently changes what the embedder sees vs. what the
    spec assumes, hurting retrieval quality without any error.
    """
    state_db.put_chunk_context(
        db_conn,
        content_hash=chunk_hash("my chunk"),
        llm_model_version="test-model-v1",
        situating_context="This chunk discusses BERT fine-tuning.",
    )
    text, was_enriched = enrich("my chunk", "doc", conn=db_conn)
    assert text == "This chunk discusses BERT fine-tuning.\n\nmy chunk"
    assert was_enriched is True


def test_enabled_uses_chunk_hash_as_cache_key(enabled, db_conn):
    """Cache key MUST be sha256(chunk_text). Otherwise two different
    chunks could pull each other's contexts (catastrophic for retrieval),
    or two identical chunks miss the cache (defeats §4.8 cost story).
    """
    state_db.put_chunk_context(
        db_conn,
        content_hash=chunk_hash("foo"),
        llm_model_version="test-model-v1",
        situating_context="ctx_FOO",
    )
    state_db.put_chunk_context(
        db_conn,
        content_hash=chunk_hash("bar"),
        llm_model_version="test-model-v1",
        situating_context="ctx_BAR",
    )

    foo_text, _ = enrich("foo", "doc", conn=db_conn)
    bar_text, _ = enrich("bar", "doc", conn=db_conn)
    assert "ctx_FOO" in foo_text and "ctx_BAR" not in foo_text
    assert "ctx_BAR" in bar_text and "ctx_FOO" not in bar_text


def test_enabled_uses_settings_llm_model_in_cache_key(enabled, db_conn, monkeypatch):
    """Model upgrade must invalidate cached contexts automatically —
    that's why `llm_model_version` is part of the composite PK. If
    enrich() hardcoded the model name instead of reading settings,
    an upgrade would silently keep serving stale contexts from the
    old model.
    """
    # Cache under model-A
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_LLM", "model-A")
    state_db.put_chunk_context(
        db_conn,
        content_hash=chunk_hash("c"),
        llm_model_version="model-A",
        situating_context="cached_for_A",
    )
    text_a, _ = enrich("c", "d", conn=db_conn)
    assert "cached_for_A" in text_a

    # Switch to model-B → cache miss → NotImplementedError (no backend yet)
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_LLM", "model-B")
    with pytest.raises(NotImplementedError):
        enrich("c", "d", conn=db_conn)


# ===================================================================== #
# Flag ON — cache MISS path
# ===================================================================== #
def test_enabled_cache_miss_raises_not_implemented(enabled, db_conn):
    """No backend wired yet (lands at 4.5c). Failing loud here means
    that turning the flag on without completing 4.5 surfaces immediately
    — far better than silently producing un-enriched embeddings while
    metadata claims `has_situating_context=True`.
    """
    with pytest.raises(NotImplementedError, match="4.5c"):
        enrich("uncached chunk", "doc", conn=db_conn)
