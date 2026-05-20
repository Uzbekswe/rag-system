"""Tests for ingestion.loaders.hf_cookbook — §4.5 contract.

Notebooks are injected as cell-list dicts; no git/network calls occur.
Pattern mirrors test_hf_docs.py: stores mocked, SQLite real.

Each test pins one §4.5 contract with a Rule-9 docstring.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("chromadb", MagicMock())
sys.modules.setdefault("bm25s", MagicMock())

from config import settings  # noqa: E402
from ingestion.loaders.hf_cookbook import (  # noqa: E402
    _cell_to_text,
    _flatten_notebook,
    _notebook_aware_split,
    load_hf_cookbook,
)
from ingestion.metadata_schema import compute_chunk_id  # noqa: E402
from storage import state_db  # noqa: E402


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
def mock_embedder():
    m = MagicMock()
    m.embed.side_effect = lambda text: [0.1] * 1024
    return m


@pytest.fixture
def mock_chroma():
    m = MagicMock()
    m.delete_by_source.return_value = 0
    return m


@pytest.fixture
def mock_bm25():
    m = MagicMock()
    m.delete_by_source.return_value = 0
    return m


@pytest.fixture
def disable_context(monkeypatch):
    monkeypatch.setattr(settings, "CONTEXTUAL_RETRIEVAL_ENABLED", False)


def _nb(path: str, cells: list[dict], **kwargs) -> dict:
    return {"notebook_path": path, "cells": cells, **kwargs}


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "source": source}


def _code(source: str, language: str = "python") -> dict:
    return {"cell_type": "code", "source": source, "language": language}


# --------------------------------------------------------------------- #
# _cell_to_text
# --------------------------------------------------------------------- #

def test_cell_to_text_code_cell_wraps_in_fenced_block():
    """Code cells must be wrapped in fenced blocks so the markdown
    splitter treats them as atomic. Without fences, code is split
    mid-function which destroys code-related retrieval.
    """
    cell = _code("def foo():\n    return 42")
    text = _cell_to_text(cell)
    assert "```python" in text
    assert "def foo():" in text
    assert text.strip().endswith("```")


def test_cell_to_text_markdown_cell_preserves_headings():
    """Markdown cells must preserve # headings so the header-prepending
    pass in _notebook_aware_split can attach them to later chunks.
    """
    cell = _md("## Section Title\n\nSome explanation.")
    text = _cell_to_text(cell)
    assert "## Section Title" in text
    assert "[CELL_TYPE: markdown]" in text


def test_cell_to_text_returns_empty_for_blank_source():
    """Blank cells (empty notebooks often have them) must return '' so
    the flattener skips them without adding spurious separators.
    """
    assert _cell_to_text({"cell_type": "markdown", "source": "   "}) == ""
    assert _cell_to_text({"cell_type": "code", "source": ""}) == ""


# --------------------------------------------------------------------- #
# _flatten_notebook
# --------------------------------------------------------------------- #

def test_flatten_notebook_prepends_title_as_h1():
    """The notebook title must be prepended as H1 so every chunk
    carries it (§4.5). Without this, 'what does notebook X cover'
    queries can't identify the notebook by name.
    """
    cells = [_md("## Intro"), _code("x = 1")]
    text = _flatten_notebook(cells, title="Fine-tuning BERT")
    assert text.startswith("# Fine-tuning BERT")


def test_flatten_notebook_preserves_cell_order():
    """Execution order is semantic in notebooks — a code cell assumes
    the variables defined by the markdown cell before it. Reordering
    breaks coherence for step-by-step recipe queries.
    """
    cells = [_md("First"), _code("x = 1"), _md("Second")]
    text = _flatten_notebook(cells, title=None)
    pos_first = text.index("First")
    pos_x = text.index("x = 1")
    pos_second = text.index("Second")
    assert pos_first < pos_x < pos_second


# --------------------------------------------------------------------- #
# _notebook_aware_split
# --------------------------------------------------------------------- #

def test_notebook_aware_split_never_cuts_mid_cell():
    """Each [CELL_TYPE: ...] block must appear intact in exactly one
    chunk. Cutting a code cell mid-block produces a broken code snippet
    which is worse than no snippet at all for API-usage queries.
    """
    # 3 code cells, each ~600 chars, with title. Target=1200 → each chunk
    # can hold ~2 cells. The split must still not cut any cell.
    cells = [
        _code("# cell 1\n" + "x = 1\n" * 50),   # ~600 chars
        _code("# cell 2\n" + "y = 2\n" * 50),
        _code("# cell 3\n" + "z = 3\n" * 50),
    ]
    flat = _flatten_notebook(cells, title="Test NB")
    chunks = _notebook_aware_split(flat, title="Test NB")
    assert len(chunks) >= 1
    # Each [CELL_TYPE: code] marker must appear in exactly one chunk
    for marker_content in ["# cell 1", "# cell 2", "# cell 3"]:
        chunks_with = sum(1 for c in chunks if marker_content in c)
        assert chunks_with == 1, f"{marker_content!r} appears in {chunks_with} chunks"


def test_notebook_aware_split_all_chunks_carry_title():
    """Every chunk must begin with the notebook title (§4.5 'Notebook
    title prepended to every chunk'). Without this, the first cell of
    a 30-page notebook has no title context and answers 'what is this
    notebook about' poorly.
    """
    # Many small cells that force multiple chunks.
    cells = [_md(f"## Section {i}\n\n" + "word " * 100) for i in range(20)]
    flat = _flatten_notebook(cells, title="My Notebook")
    chunks = _notebook_aware_split(flat, title="My Notebook")
    assert len(chunks) >= 2, "test setup expected multiple chunks"
    for c in chunks:
        assert "My Notebook" in c


# --------------------------------------------------------------------- #
# End-to-end happy path
# --------------------------------------------------------------------- #

def test_load_hf_cookbook_ingests_notebook_into_both_stores(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Core §4.5 contract: one notebook in → chunks in BOTH stores with
    matching ids AND a state_db row.
    """
    notebooks = [_nb(
        "notebooks/en/my_recipe.ipynb",
        [_md("# Recipe Title\n\nThis notebook shows how to fine-tune."),
         _code("model = AutoModel.from_pretrained('bert-base-uncased')"),
         _md("## Training\n\n" + "description " * 100)],
        title="Recipe Title",
    )]
    stats = load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks,
    )

    assert stats["docs_ingested"] == 1
    assert stats["chunks_added"] > 0

    mock_chroma.add_chunks.assert_called()
    mock_bm25.add_chunks.assert_called()
    # All store call ids must match across stores
    all_chroma_ids = [
        id_ for call in mock_chroma.add_chunks.call_args_list
        for id_ in call.kwargs["ids"]
    ]
    all_bm25_ids = [
        id_ for call in mock_bm25.add_chunks.call_args_list
        for id_ in call.kwargs["ids"]
    ]
    assert all_chroma_ids == all_bm25_ids


# --------------------------------------------------------------------- #
# L1 dedup
# --------------------------------------------------------------------- #

def test_load_hf_cookbook_skips_unchanged_notebook(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Unchanged notebook (same path + same cells) must be skipped on
    the second run. Cookbooks are git-tracked; re-ingesting every run
    re-embeds thousands of cells unnecessarily.
    """
    notebooks = [_nb("notebooks/en/nb.ipynb", [_md("Same content always.")])]
    load_hf_cookbook(conn=db_conn, embedder=mock_embedder,
                     chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks)
    mock_chroma.add_chunks.reset_mock()

    s2 = load_hf_cookbook(conn=db_conn, embedder=mock_embedder,
                          chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks)
    assert s2["docs_skipped"] == 1
    mock_chroma.add_chunks.assert_not_called()


def test_load_hf_cookbook_reingests_on_cell_change(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Modified notebook (same path, different cells): old chunks cleaned,
    new chunks added. Stale chunks from an old notebook version produce
    stale code citations.
    """
    path = "notebooks/en/updating.ipynb"
    load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        notebooks=[_nb(path, [_md("Version 1 content.")])],
    )
    mock_chroma.delete_by_source.return_value = 1
    mock_bm25.delete_by_source.return_value = 1

    s2 = load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        notebooks=[_nb(path, [_md("Version 2 — completely different.")])],
    )
    assert s2["docs_cleaned"] == 1
    assert s2["docs_ingested"] == 1
    mock_chroma.delete_by_source.assert_called_with("cookbook", path)
    mock_bm25.delete_by_source.assert_called_with("cookbook", path)


# --------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------- #

def test_load_hf_cookbook_metadata_has_notebook_path(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """notebook_path is required by §4.11. Missing it breaks
    'filter by notebook' metadata queries (§5.6).
    """
    path = "notebooks/en/classification.ipynb"
    load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        notebooks=[_nb(path, [_md("Content.")])],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    for m in metas:
        assert m["source_type"] == "cookbook"
        assert m["notebook_path"] == path


def test_load_hf_cookbook_chunk_id_derivation(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """chunk_id must equal compute_chunk_id(notebook_path, chunk_index).
    Drift in id derivation breaks the §4.12 cross-store lookup.
    """
    path = "notebooks/en/id_test.ipynb"
    load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        notebooks=[_nb(path, [_md("Content for id test.")])],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    for i, m in enumerate(metas):
        assert ids[i] == compute_chunk_id(path, m["chunk_index"])


# --------------------------------------------------------------------- #
# Defensive handling
# --------------------------------------------------------------------- #

def test_load_hf_cookbook_skips_notebook_with_no_path(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Without notebook_path we can't L1-dedup or write state_db.
    Skip rather than crash.
    """
    notebooks = [
        {"cells": [_md("No path.")]},
        _nb("notebooks/en/ok.ipynb", [_md("Has path.")]),
    ]
    stats = load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_cookbook_skips_notebook_with_empty_cells(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """A notebook with no non-blank cells produces nothing. Skip it to
    avoid a zero-chunk state_db row that confuses the consistency check.
    """
    notebooks = [
        _nb("notebooks/en/empty.ipynb", []),
        _nb("notebooks/en/real.ipynb", [_md("Real content.")]),
    ]
    stats = load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_cookbook_respects_limit(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """limit= caps notebooks processed — required for smoke tests."""
    notebooks = [_nb(f"notebooks/en/nb{i}.ipynb", [_md(f"Content {i}.")]) for i in range(10)]
    stats = load_hf_cookbook(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, notebooks=notebooks, limit=3,
    )
    assert stats["docs_seen"] == 3
