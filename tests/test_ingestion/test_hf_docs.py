"""Tests for ingestion.loaders.hf_docs — §4.2 + first end-to-end test.

This is the first test file that exercises the FULL ingestion pipeline:
splitter + dedup + context (stub) + embedder + chroma + bm25 + state_db.
The embedder and stores are mocked; SQLite is real (tmp_path). The
dataset is an injected list of dicts so we don't install `datasets`.

Each test pins one Phase-4.2 contract with a Rule-9 docstring stating
what breaks downstream if the behavior drifts.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

# Pre-mock so loader's transitive imports work without heavy deps installed.
sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("chromadb", MagicMock())
sys.modules.setdefault("bm25s", MagicMock())

from config import settings  # noqa: E402
from ingestion.loaders.hf_docs import (  # noqa: E402
    _parse_source_path,
    load_hf_docs,
)
from ingestion.metadata_schema import compute_chunk_id  # noqa: E402
from storage import state_db  # noqa: E402


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest.fixture
def db_conn(tmp_path):
    """Fresh SQLite with schema applied."""
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)
    with state_db.get_conn(db_path) as conn:
        yield conn


@pytest.fixture
def mock_embedder():
    """Embedder that returns a 1024-dim zero-ish vector for any input."""
    m = MagicMock()
    m.embed.side_effect = lambda text: [0.1] * 1024
    return m


@pytest.fixture
def mock_chroma():
    """Chroma store mock — records add_chunks / delete_by_source calls."""
    m = MagicMock()
    m.delete_by_source.return_value = 0  # default to nothing-to-delete
    return m


@pytest.fixture
def mock_bm25():
    """bm25 store mock — symmetric API."""
    m = MagicMock()
    m.delete_by_source.return_value = 0
    return m


@pytest.fixture
def disable_context(monkeypatch):
    """Force stub mode for the context module — Phase 4.4 contract."""
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", False)


def _row(source: str, text: str) -> dict:
    """Construct one dataset row in the m-ric/huggingface_doc format."""
    return {"source": source, "text": text}


# ===================================================================== #
# _parse_source_path
# ===================================================================== #
def test_parse_source_path_extracts_repo_lang_and_doc_path():
    """Happy path on a canonical dataset row. If parsing slips, every
    docs metadata field is wrong — `repo` becomes garbage, downstream
    `filter={repo: "transformers"}` queries return nothing.
    """
    repo, doc_path, lang = _parse_source_path(
        "huggingface/transformers/docs/source/en/model_doc/bert.md"
    )
    assert repo == "transformers"
    assert doc_path == "model_doc/bert"
    assert lang == "en"


def test_parse_source_path_handles_nested_doc_paths():
    """Nested API ref paths like `api/loaders.md` must preserve their
    structure in `doc_path` — `model_doc/bert` is meaningful, just
    `bert` loses the section.
    """
    repo, doc_path, lang = _parse_source_path(
        "huggingface/diffusers/docs/source/en/api/loaders.md"
    )
    assert (repo, doc_path, lang) == ("diffusers", "api/loaders", "en")


def test_parse_source_path_falls_back_on_unparseable_input():
    """A malformed `source` field shouldn't crash a 5000-doc ingestion;
    fall back to safe defaults. The hf_docs loader gets a lot of data,
    we can't assume every row is perfectly formed.
    """
    repo, doc_path, lang = _parse_source_path("weird/path/structure.md")
    # No crash; produces *some* values
    assert repo == "weird"
    assert lang == "en"  # default


# ===================================================================== #
# End-to-end happy path
# ===================================================================== #
def test_load_hf_docs_ingests_documents_into_both_stores(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """The core contract: one document in → chunks land in BOTH stores
    with matching ids, AND state_db gets an ingested_documents row.
    Without this, the §4.12 startup consistency check fails immediately.
    """
    dataset = [_row(
        "huggingface/transformers/docs/source/en/quicktour.md",
        "# Quicktour\n\n" + "Word " * 500,  # forces multi-chunk split
    )]
    stats = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, dataset=dataset,
    )

    assert stats["docs_ingested"] == 1
    assert stats["chunks_added"] > 0

    # Both stores were called once with matching ids
    mock_chroma.add_chunks.assert_called_once()
    mock_bm25.add_chunks.assert_called_once()
    chroma_ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    bm25_ids = mock_bm25.add_chunks.call_args.kwargs["ids"]
    assert chroma_ids == bm25_ids

    # state_db row created
    row = db_conn.execute(
        "SELECT chunk_count FROM ingested_documents "
        "WHERE source_type='docs' AND source_key=?",
        ("huggingface/transformers/docs/source/en/quicktour.md",),
    ).fetchone()
    assert row is not None
    assert row["chunk_count"] == stats["chunks_added"]


# ===================================================================== #
# L1 dedup branches
# ===================================================================== #
def test_load_hf_docs_skips_unchanged_document_on_second_run(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Re-ingesting unchanged content must be a no-op. This is the
    cache-hit path that keeps re-ingestion cheap (§4.9 L1). Regression =
    re-running ingestion does full work every time.
    """
    dataset = [_row(
        "huggingface/peft/docs/source/en/quicktour.md",
        "# Hello\n\nSome content here.",
    )]
    # First run — ingests
    s1 = load_hf_docs(conn=db_conn, embedder=mock_embedder,
                     chroma=mock_chroma, bm25=mock_bm25, dataset=dataset)
    assert s1["docs_ingested"] == 1
    mock_chroma.add_chunks.reset_mock()
    mock_bm25.add_chunks.reset_mock()

    # Second run — same content → skipped
    s2 = load_hf_docs(conn=db_conn, embedder=mock_embedder,
                     chroma=mock_chroma, bm25=mock_bm25, dataset=dataset)
    assert s2["docs_skipped"] == 1
    assert s2["docs_ingested"] == 0
    mock_chroma.add_chunks.assert_not_called()
    mock_bm25.add_chunks.assert_not_called()


def test_load_hf_docs_cleans_then_reingests_on_content_change(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """When the same source_key reappears with new content, OLD chunks
    must be deleted from BOTH stores before NEW chunks are added. If we
    only delete from one or skip cleanup, stale chunks coexist with new
    ones and citations point to wrong text.
    """
    source = "huggingface/transformers/docs/source/en/changing.md"
    # First run with content v1
    load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=[_row(source, "Original content")],
    )
    # delete_by_source returns matching counts (both 0 first time)
    mock_chroma.delete_by_source.assert_not_called()
    mock_bm25.delete_by_source.assert_not_called()

    # Now make delete_by_source return matching counts for cleanup path
    mock_chroma.delete_by_source.return_value = 1
    mock_bm25.delete_by_source.return_value = 1

    # Second run with different content under same source_key
    s2 = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=[_row(source, "Completely different content now.")],
    )
    assert s2["docs_cleaned"] == 1
    assert s2["docs_ingested"] == 1
    # Both stores got the cleanup call
    mock_chroma.delete_by_source.assert_called_once_with("docs", source)
    mock_bm25.delete_by_source.assert_called_once_with("docs", source)


# ===================================================================== #
# L2 dedup
# ===================================================================== #
def test_load_hf_docs_drops_intra_document_duplicate_chunks(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """If a markdown document repeats the same block, L2 dedup must
    drop the dup. Otherwise the same content gets embedded twice,
    skewing retrieval scores toward repeated text.
    """
    # Two IDENTICAL fenced code blocks surrounded by prose. The splitter
    # emits each code block as its own atomic chunk (per 4b), so we end
    # up with two identical chunks the L2 deduper must catch.
    # NOTE: both blocks must be surrounded by prose, not at start/end.
    # The loader does `.strip()` on the input text — if a code block sits
    # at the boundary, its atomic span loses its trailing newline and the
    # two chunks differ by one byte. Sandwiching with prose is what real
    # docs look like anyway.
    code_block = "```python\n" + "y = 1\n" * 100 + "```"
    text = (
        "Intro prose.\n\n"
        + code_block
        + "\n\nMiddle prose.\n\n"
        + code_block
        + "\n\nClosing prose."
    )
    dataset = [_row(
        "huggingface/transformers/docs/source/en/repeats.md",
        text,
    )]
    stats = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, dataset=dataset,
    )
    # At least one dup should have been dropped given the repeated blocks
    assert stats["chunks_dropped_l2_dedup"] >= 1


# ===================================================================== #
# Metadata correctness
# ===================================================================== #
def test_load_hf_docs_populates_repo_and_doc_path_metadata(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """The §4.2 metadata fields (repo, doc_path) must reach the store.
    Without them, the §5.6 metadata filter `where={repo: "transformers"}`
    returns nothing and per-library scoping breaks.
    """
    source = "huggingface/diffusers/docs/source/en/api/loaders.md"
    load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=[_row(source, "# Loaders\n\nSome content.")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    assert all(m["source_type"] == "docs" for m in metas)
    assert all(m["repo"] == "diffusers" for m in metas)
    assert all(m["doc_path"] == "api/loaders" for m in metas)
    assert all(m["language"] == "en" for m in metas)


def test_load_hf_docs_metadata_includes_simhash_and_chunk_id(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Every chunk must carry a `simhash` (§4.9 L3) and a stable
    `chunk_id` (§4.2). Missing either breaks the L3 near-dup pass and
    the §4.12 consistency check respectively.
    """
    load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=[_row("huggingface/peft/docs/source/en/x.md", "Hello world")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    for i, m in enumerate(metas):
        assert isinstance(m["simhash"], int)
        # Per §4.2 chunk_id derivation
        assert m["chunk_id"] == ids[i]
        assert m["chunk_id"] == compute_chunk_id(m["source_key"], m["chunk_index"])


def test_load_hf_docs_has_situating_context_false_in_stub_mode(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """With CONTEXTUAL_RETRIEVAL_ENABLED=false (Phase 4.4 default),
    every chunk's metadata flag must be False. If this lies, the §4.8
    cache hit rate metric becomes meaningless.
    """
    load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=[_row("huggingface/peft/docs/source/en/x.md", "Hello world")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    assert all(m["has_situating_context"] is False for m in metas)


# ===================================================================== #
# Defensive handling
# ===================================================================== #
def test_load_hf_docs_skips_empty_or_missing_text(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Rows with empty/missing text or source must be skipped, not
    crash. m-ric/huggingface_doc has ~5000 rows; one malformed row
    shouldn't fail the whole run.
    """
    dataset = [
        _row("huggingface/x/docs/source/en/empty.md", ""),
        _row("huggingface/x/docs/source/en/whitespace.md", "   \n\n  "),
        {"source": "no-text-field-at-all.md"},
        {"text": "no-source-field-at-all"},
        _row("huggingface/x/docs/source/en/ok.md", "Real content here"),
    ]
    stats = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, dataset=dataset,
    )
    assert stats["docs_seen"] == 5
    assert stats["docs_skipped"] == 4
    assert stats["docs_ingested"] == 1


def test_load_hf_docs_respects_limit_parameter(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """limit= caps rows processed — required for smoke tests against
    the real ~5000-row dataset (4h smoke_test.py).
    """
    dataset = [
        _row(f"huggingface/x/docs/source/en/doc_{i}.md", f"content {i}")
        for i in range(10)
    ]
    stats = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        dataset=dataset, limit=3,
    )
    assert stats["docs_seen"] == 3


# ===================================================================== #
# Multi-document run + stats accuracy
# ===================================================================== #
def test_load_hf_docs_stats_sum_correctly_across_documents(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Stats are the human-facing readout of an ingestion run. Bad
    sums mean operators can't trust the success report.
    """
    dataset = [
        _row(f"huggingface/transformers/docs/source/en/d{i}.md", f"# Doc {i}\n\nUnique content number {i} written here.")
        for i in range(5)
    ]
    stats = load_hf_docs(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, dataset=dataset,
    )
    assert stats["docs_seen"] == 5
    assert stats["docs_skipped"] == 0
    assert stats["docs_ingested"] == 5
    assert stats["docs_cleaned"] == 0
    assert stats["chunks_added"] >= 5  # at least one chunk per doc

    # Verify state_db has 5 rows
    n = db_conn.execute(
        "SELECT COUNT(*) FROM ingested_documents WHERE source_type='docs'"
    ).fetchone()[0]
    assert n == 5
