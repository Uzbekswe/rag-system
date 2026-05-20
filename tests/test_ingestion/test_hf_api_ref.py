"""Tests for ingestion.loaders.hf_api_ref — §4.6 contract.

The hardest source for retrieval quality: parameter tables must be atomic,
entity_name must be in metadata for exact-match boosting.
Pattern mirrors test_hf_docs.py: stores mocked, SQLite real, pages injected.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("chromadb", MagicMock())
sys.modules.setdefault("bm25s", MagicMock())

from config import settings  # noqa: E402
from ingestion.loaders.hf_api_ref import (  # noqa: E402
    _api_aware_split,
    load_hf_api_ref,
)
from ingestion.metadata_schema import compute_chunk_id  # noqa: E402
from storage import state_db  # noqa: E402

_API_CHUNK_MAX = 2048  # must match the loader constant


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


def _page(url: str, text: str, library: str = "transformers", **kwargs) -> dict:
    return {"url": url, "text": text, "library": library, **kwargs}


# --------------------------------------------------------------------- #
# _api_aware_split — the most important split contract for this source
# --------------------------------------------------------------------- #

def test_api_aware_split_short_text_is_one_chunk():
    """API entities ≤ 2048 chars must stay in one chunk (§4.6). A
    truncated method signature is useless; the caller must see the
    entire signature + parameter table together.
    """
    text = "## AutoModel.from_pretrained\n\n" + "description " * 50
    chunks = _api_aware_split(text)
    assert len(chunks) == 1
    assert text in chunks[0]


def test_api_aware_split_large_text_splits_at_examples_boundary():
    """When an API page exceeds 2048 chars, the split must occur at the
    'Examples' heading, keeping signature+params in chunk A and examples
    in chunk B. Splitting mid-parameter-table is the worst retrieval
    failure for API queries (§4.6).
    """
    # 80 rows × 31 chars/row = 2480 chars for params alone — well over 2048
    params = "| param | type | description |\n| --- | --- | --- |\n" + \
             "| lr | float | learning rate |\n" * 80
    text = (
        f"## Trainer.__init__\n\nSome description.\n\n{params}\n\n"
        "## Examples\n\n```python\ntrainer = Trainer()\n```\n"
    )
    assert len(text) > _API_CHUNK_MAX, "test setup: text must exceed chunk max"
    chunks = _api_aware_split(text)
    assert len(chunks) == 2
    # Params in chunk A, examples in chunk B
    assert "| param | type |" in chunks[0]
    assert "## Examples" in chunks[1]


def test_api_aware_split_parameter_table_never_split():
    """The parameter table must appear intact in exactly one chunk.
    A half-table chunk is the canonical worst-case for API retrieval:
    the column meanings are gone, parameter descriptions are truncated.
    """
    # 150 rows × 22 chars/row = 3300 chars — forces split, table must be atomic
    big_table = (
        "| param | type | description |\n"
        "| --- | --- | --- |\n"
        + "| x | int | value x |\n" * 150
    )
    text = f"## MyClass.fit\n\nDescription.\n\n{big_table}"
    assert len(text) > _API_CHUNK_MAX, "test setup: text must exceed chunk max"
    chunks = _api_aware_split(text)
    # Header row appears in exactly one chunk
    count = sum(1 for c in chunks if "| param | type | description |" in c)
    assert count == 1, f"parameter table header appeared in {count} chunks"


def test_api_aware_split_returns_boundary_recognized():
    """'Returns' heading also triggers the split, ensuring that the
    signature+params block lands in one chunk and the return-value
    description lands in the next.
    """
    # 170 rows × 12 chars/row = 2040 chars + ~80 chars header/text > 2048 total
    params = "| arg | desc |\n| --- | --- |\n" + "| x | val |\n" * 170
    text = f"## func\n\n{params}\n\n## Returns\n\nSome return description here.\n"
    assert len(text) > _API_CHUNK_MAX, "test setup: text must exceed chunk max"
    chunks = _api_aware_split(text)
    assert any("## Returns" in c for c in chunks)
    # params must be in a chunk that doesn't also contain '## Returns'
    param_chunks = [c for c in chunks if "| arg | desc |" in c]
    assert all("## Returns" not in c for c in param_chunks)


# --------------------------------------------------------------------- #
# End-to-end happy path
# --------------------------------------------------------------------- #

def test_load_hf_api_ref_ingests_page_into_both_stores(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Core §4.6 contract: one page in → chunks in BOTH stores with
    matching ids AND a state_db row.
    """
    pages = [_page(
        "https://huggingface.co/docs/transformers/en/api/auto",
        "## AutoModel\n\nAuto-class for model loading.\n\n" + "detail " * 100,
        entity_name="AutoModel",
        entity_type="class",
    )]
    stats = load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages,
    )

    assert stats["docs_ingested"] == 1
    assert stats["chunks_added"] > 0

    mock_chroma.add_chunks.assert_called()
    mock_bm25.add_chunks.assert_called()
    all_chroma_ids = [id_ for call in mock_chroma.add_chunks.call_args_list
                      for id_ in call.kwargs["ids"]]
    all_bm25_ids = [id_ for call in mock_bm25.add_chunks.call_args_list
                    for id_ in call.kwargs["ids"]]
    assert all_chroma_ids == all_bm25_ids


# --------------------------------------------------------------------- #
# L1 dedup
# --------------------------------------------------------------------- #

def test_load_hf_api_ref_skips_unchanged_page(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Same URL + same content → skip on second run. API ref pages are
    versioned; re-crawling an unchanged page should be a cheap no-op.
    """
    pages = [_page("https://huggingface.co/docs/transformers/en/api/auto",
                   "AutoModel description.")]
    load_hf_api_ref(conn=db_conn, embedder=mock_embedder,
                    chroma=mock_chroma, bm25=mock_bm25, pages=pages)
    mock_chroma.add_chunks.reset_mock()

    s2 = load_hf_api_ref(conn=db_conn, embedder=mock_embedder,
                         chroma=mock_chroma, bm25=mock_bm25, pages=pages)
    assert s2["docs_skipped"] == 1
    mock_chroma.add_chunks.assert_not_called()


def test_load_hf_api_ref_reingests_on_content_change(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Updated page (new parameter added): old chunks deleted from BOTH
    stores before new chunks added. Stale API docs cause incorrect
    'how do I call this' answers.
    """
    url = "https://huggingface.co/docs/transformers/en/api/auto"
    load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        pages=[_page(url, "Old content.")],
    )
    mock_chroma.delete_by_source.return_value = 1
    mock_bm25.delete_by_source.return_value = 1

    s2 = load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        pages=[_page(url, "New content with added parameter.")],
    )
    assert s2["docs_cleaned"] == 1
    assert s2["docs_ingested"] == 1
    mock_chroma.delete_by_source.assert_called_with("api_ref", url)
    mock_bm25.delete_by_source.assert_called_with("api_ref", url)


# --------------------------------------------------------------------- #
# Metadata — entity_name is the critical field
# --------------------------------------------------------------------- #

def test_load_hf_api_ref_metadata_required_fields(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """url, library, entity_name are required by §4.11 for api_ref.
    entity_name drives exact-match boosting in §5.6. Missing it means
    'how do I call AutoModel.from_pretrained' can't match by name.
    """
    pages = [_page(
        "https://huggingface.co/docs/transformers/en/api/auto",
        "AutoModel description.",
        library="transformers",
        entity_name="AutoModel",
        entity_type="class",
        version="4.40.0",
    )]
    load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages,
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    for m in metas:
        assert m["source_type"] == "api_ref"
        assert m["url"] == "https://huggingface.co/docs/transformers/en/api/auto"
        assert m["library"] == "transformers"
        assert m["entity_name"] == "AutoModel"
        assert m["entity_type"] == "class"
        assert m["version"] == "4.40.0"


def test_load_hf_api_ref_entity_name_falls_back_to_url_tail(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """If entity_name is not provided, fall back to the URL's last path
    segment. Better than no entity_name at all (which fails schema
    validation). This handles pages that don't provide it explicitly.
    """
    pages = [_page(
        "https://huggingface.co/docs/transformers/en/api/auto_model",
        "Description of auto_model.",
    )]
    load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages,
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    assert metas[0]["entity_name"] == "auto_model"


def test_load_hf_api_ref_chunk_id_derivation(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """chunk_id must equal compute_chunk_id(url, chunk_index).
    Correct derivation is required for the §4.12 consistency lookup.
    """
    url = "https://huggingface.co/docs/transformers/en/api/auto"
    load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        pages=[_page(url, "AutoModel content.", entity_name="AutoModel")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    for i, m in enumerate(metas):
        assert ids[i] == compute_chunk_id(url, m["chunk_index"])


# --------------------------------------------------------------------- #
# Defensive handling
# --------------------------------------------------------------------- #

def test_load_hf_api_ref_skips_page_missing_url(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Without url we can't deduplicate or write a meaningful row."""
    pages = [
        {"text": "no url", "library": "transformers"},
        _page("https://huggingface.co/docs/transformers/en/api/auto", "Good content."),
    ]
    stats = load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_api_ref_skips_page_missing_library(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """library is required by §4.11 (api_ref must have library for
    'filter by library' metadata queries). Skip without it.
    """
    pages = [
        {"url": "https://example.com/api/foo", "text": "content"},
        _page("https://huggingface.co/docs/transformers/en/api/auto", "Good.", library="transformers"),
    ]
    stats = load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_api_ref_respects_limit(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """limit= caps pages processed — required for smoke tests."""
    pages = [
        _page(f"https://huggingface.co/docs/transformers/en/api/mod{i}",
              f"Content {i}.", entity_name=f"Module{i}")
        for i in range(10)
    ]
    stats = load_hf_api_ref(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, pages=pages, limit=4,
    )
    assert stats["docs_seen"] == 4
