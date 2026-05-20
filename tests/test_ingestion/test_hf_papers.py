"""Tests for ingestion.loaders.hf_papers — §4.4 contract.

Phase 1 ingests abstracts only. Each abstract becomes exactly one chunk.
Pattern mirrors test_hf_docs.py: stores mocked, SQLite real, papers injected.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("chromadb", MagicMock())
sys.modules.setdefault("bm25s", MagicMock())

from config import settings  # noqa: E402
from ingestion.loaders.hf_papers import load_hf_papers  # noqa: E402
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


def _paper(arxiv_id: str, abstract: str, **kwargs) -> dict:
    return {
        "arxiv_id": arxiv_id,
        "abstract": abstract,
        "hf_paper_url": f"https://huggingface.co/papers/{arxiv_id}",
        **kwargs,
    }


# --------------------------------------------------------------------- #
# Core contract: one abstract = one chunk
# --------------------------------------------------------------------- #

def test_load_hf_papers_one_chunk_per_abstract(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """§4.4: abstracts are single-chunk documents. Splitting an abstract
    into multiple chunks destroys the sentence-level coherence that makes
    abstract embedding work. The whole abstract must embed as one unit.
    """
    papers = [_paper("2310.01848", "This paper proposes a novel approach. " * 10)]
    stats = load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers,
    )

    assert stats["docs_ingested"] == 1
    assert stats["chunks_added"] == 1

    docs = mock_chroma.add_chunks.call_args.kwargs["documents"]
    assert len(docs) == 1, "abstract must produce exactly one chunk"


def test_load_hf_papers_ingests_into_both_stores(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Core §4.3 contract: both stores receive the same chunk id.
    Divergent ids break the §4.12 startup consistency check.
    """
    papers = [_paper("2005.11401", "We present RAG: Retrieval-Augmented Generation.")]
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers,
    )

    mock_chroma.add_chunks.assert_called_once()
    mock_bm25.add_chunks.assert_called_once()
    chroma_ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    bm25_ids = mock_bm25.add_chunks.call_args.kwargs["ids"]
    assert chroma_ids == bm25_ids


# --------------------------------------------------------------------- #
# L1 dedup — arXiv ID is the key
# --------------------------------------------------------------------- #

def test_load_hf_papers_skips_unchanged_paper(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Re-ingesting the same arXiv ID + same abstract must be a no-op.
    arXiv abstracts rarely change; re-embedding them every run wastes
    compute and pollutes the §7.1 ingestion trace.
    """
    papers = [_paper("2310.01848", "Same abstract text always.")]
    load_hf_papers(conn=db_conn, embedder=mock_embedder,
                   chroma=mock_chroma, bm25=mock_bm25, papers=papers)
    mock_chroma.add_chunks.reset_mock()
    mock_bm25.add_chunks.reset_mock()

    s2 = load_hf_papers(conn=db_conn, embedder=mock_embedder,
                        chroma=mock_chroma, bm25=mock_bm25, papers=papers)
    assert s2["docs_skipped"] == 1
    mock_chroma.add_chunks.assert_not_called()
    mock_bm25.add_chunks.assert_not_called()


def test_load_hf_papers_reingests_on_abstract_change(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """If the same arXiv ID returns with a revised abstract, the old
    chunk must be deleted from both stores before the new one is added.
    """
    arxiv_id = "2310.01848"
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        papers=[_paper(arxiv_id, "Original abstract.")],
    )
    mock_chroma.delete_by_source.return_value = 1
    mock_bm25.delete_by_source.return_value = 1

    s2 = load_hf_papers(
        conn=db_conn, embedder=mock_embedder, chroma=mock_chroma, bm25=mock_bm25,
        papers=[_paper(arxiv_id, "Revised abstract with new content.")],
    )
    assert s2["docs_cleaned"] == 1
    assert s2["docs_ingested"] == 1
    mock_chroma.delete_by_source.assert_called_with("paper", arxiv_id)
    mock_bm25.delete_by_source.assert_called_with("paper", arxiv_id)


# --------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------- #

def test_load_hf_papers_required_metadata(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """§4.4 requires arxiv_id in metadata. title, authors, categories,
    hf_paper_url, and arxiv_url are written when provided.
    Missing arxiv_id breaks 'find papers by id' metadata filter queries.
    """
    papers = [_paper(
        "2005.11401",
        "Abstract text.",
        title="Retrieval-Augmented Generation",
        authors=["Patrick Lewis", "Ethan Perez"],
        publication_date="2020-05-22",
        categories=["cs.CL", "cs.LG"],
        arxiv_url="https://arxiv.org/abs/2005.11401",
    )]
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers,
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    assert len(metas) == 1
    m = metas[0]
    assert m["source_type"] == "paper"
    assert m["arxiv_id"] == "2005.11401"
    assert m["title"] == "Retrieval-Augmented Generation"
    assert m["authors"] == ["Patrick Lewis", "Ethan Perez"]
    assert m["publication_date"] == "2020-05-22"
    assert m["categories"] == ["cs.CL", "cs.LG"]


def test_load_hf_papers_chunk_id_uses_arxiv_id_as_source_key(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """source_key for papers is the arXiv ID (not a URL). chunk_id must
    be compute_chunk_id(arxiv_id, 0). Wrong source_key means the
    §4.12 cross-store id lookup fails for every paper chunk.
    """
    arxiv_id = "2310.01848"
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        papers=[_paper(arxiv_id, "Abstract content.")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    m = metas[0]
    assert m["source_key"] == arxiv_id
    assert ids[0] == compute_chunk_id(arxiv_id, 0)


def test_load_hf_papers_source_type_is_paper(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """source_type='paper' is required by §4.11 and drives the
    §5.6 metadata filter for paper-scoped queries. Wrong source_type
    means paper queries hit docs/blog chunks and vice versa.
    """
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        papers=[_paper("2310.01848", "Abstract content.")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    assert all(m["source_type"] == "paper" for m in metas)


# --------------------------------------------------------------------- #
# Defensive handling
# --------------------------------------------------------------------- #

def test_load_hf_papers_skips_missing_arxiv_id(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Without an arXiv ID we can't deduplicate or construct a source_key.
    Skip rather than crash — one bad scrape result shouldn't fail the run.
    """
    papers = [
        {"abstract": "No id here."},
        _paper("2310.01848", "Good paper."),
    ]
    stats = load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers,
    )
    assert stats["docs_seen"] == 2
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_papers_skips_empty_abstract(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """An empty abstract produces a zero-length chunk — useless for
    retrieval and wasteful for embedding. Skip it.
    """
    papers = [
        _paper("2310.00001", ""),
        _paper("2310.00002", "Real abstract content."),
    ]
    stats = load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_papers_respects_limit(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """limit= caps papers processed — required for smoke tests."""
    papers = [_paper(f"2310.{i:05d}", f"Abstract {i}.") for i in range(10)]
    stats = load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, papers=papers, limit=4,
    )
    assert stats["docs_seen"] == 4


def test_load_hf_papers_state_db_row_created(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """state_db must record chunk_count=1 per paper. Missing row means
    the §4.12 consistency check reports a phantom mismatch between
    chroma/bm25 counts and state_db counts.
    """
    arxiv_id = "2005.11401"
    load_hf_papers(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        papers=[_paper(arxiv_id, "Abstract content.")],
    )
    row = db_conn.execute(
        "SELECT chunk_count FROM ingested_documents "
        "WHERE source_type='paper' AND source_key=?",
        (arxiv_id,),
    ).fetchone()
    assert row is not None
    assert row["chunk_count"] == 1
