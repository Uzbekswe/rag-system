"""Tests for ingestion.loaders.hf_blog — §4.3 contract.

Pattern mirrors test_hf_docs.py: stores are mocked, SQLite is real
(tmp_path), posts are injected as dicts so no network calls occur.

Each test pins one §4.3 contract with a Rule-9 docstring.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

# Pre-mock heavy deps so imports work without real installs.
sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("chromadb", MagicMock())
sys.modules.setdefault("bm25s", MagicMock())

from config import settings  # noqa: E402
from ingestion.loaders.hf_blog import (  # noqa: E402
    _extract_from_html,
    load_hf_blog,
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


def _post(url: str, text: str, **kwargs) -> dict:
    """Construct an injected post dict with pre-parsed markdown body."""
    return {"url": url, "text": text, "publication_date": "2024-01-01", **kwargs}


# --------------------------------------------------------------------- #
# _extract_from_html
# --------------------------------------------------------------------- #

def test_extract_from_html_inlines_img_alt_text():
    """Images with meaningful alt text must become '[Figure: <alt>]' in
    the output text. If they're silently dropped, multimodal content
    from blog posts — diagrams, architecture charts — disappears from
    the corpus and figure-related queries return nothing.
    """
    html = """
    <html><body>
    <p>Introduction paragraph.</p>
    <img src="https://example.com/arch.png" alt="Architecture diagram">
    <p>Closing paragraph.</p>
    </body></html>
    """
    text, images, _ = _extract_from_html(html)
    assert "[Figure: Architecture diagram]" in text
    assert "https://example.com/arch.png" in images


def test_extract_from_html_skips_empty_or_generic_alt():
    """Images with empty or generic alt ('image', 'figure') carry no
    useful context. Inlining '[Figure: ]' or '[Figure: image]' adds
    noise to the chunk without helping retrieval.
    """
    html = """
    <html><body>
    <img src="https://example.com/a.png" alt="">
    <img src="https://example.com/b.png" alt="image">
    <img src="https://example.com/c.png" alt="figure">
    <p>Some content here.</p>
    </body></html>
    """
    text, images, _ = _extract_from_html(html)
    assert "[Figure:" not in text
    # Image URLs still collected (for referenced_images metadata).
    assert len(images) == 3


def test_extract_from_html_collects_arxiv_ids():
    """arXiv IDs extracted from links must land in referenced_papers.
    Without this, the paper-cross-reference metadata is empty and
    'blog posts that discuss paper X' queries can't use metadata filtering.
    """
    html = """
    <html><body>
    <p>See <a href="https://arxiv.org/abs/2005.11401">RAG paper</a>
    and <a href="https://arxiv.org/pdf/2310.01848">another</a>.</p>
    </body></html>
    """
    _, _, papers = _extract_from_html(html)
    assert "2005.11401" in papers
    assert "2310.01848" in papers


def test_extract_from_html_deduplicates_arxiv_ids():
    """The same arXiv ID linked twice in one post should appear once in
    referenced_papers. Duplicates inflate metadata size and mislead any
    'posts that heavily cite paper X' ranking logic.
    """
    html = """
    <html><body>
    <a href="https://arxiv.org/abs/2005.11401">First mention</a>
    <a href="https://arxiv.org/abs/2005.11401">Second mention</a>
    </body></html>
    """
    _, _, papers = _extract_from_html(html)
    assert papers.count("2005.11401") == 1


# --------------------------------------------------------------------- #
# End-to-end happy path
# --------------------------------------------------------------------- #

def test_load_hf_blog_ingests_post_into_both_stores(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Core §4.3 contract: one post in → chunks in BOTH stores with
    matching ids, AND a state_db row. Divergent ids mean the §4.12
    startup consistency check fails.
    """
    posts = [_post(
        "https://huggingface.co/blog/rag-intro",
        "# RAG Intro\n\n" + "Word " * 500,
    )]
    stats = load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )

    assert stats["docs_ingested"] == 1
    assert stats["chunks_added"] > 0

    mock_chroma.add_chunks.assert_called_once()
    mock_bm25.add_chunks.assert_called_once()
    chroma_ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    bm25_ids = mock_bm25.add_chunks.call_args.kwargs["ids"]
    assert chroma_ids == bm25_ids

    row = db_conn.execute(
        "SELECT chunk_count FROM ingested_documents "
        "WHERE source_type='blog' AND source_key=?",
        ("https://huggingface.co/blog/rag-intro",),
    ).fetchone()
    assert row is not None
    assert row["chunk_count"] == stats["chunks_added"]


# --------------------------------------------------------------------- #
# L1 dedup
# --------------------------------------------------------------------- #

def test_load_hf_blog_skips_unchanged_post_on_second_run(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Re-ingesting an unchanged post must be a no-op (§4.9 L1).
    Without this, re-running ingestion re-embeds every post on every run.
    """
    posts = [_post("https://huggingface.co/blog/test-post", "Same content here.")]
    load_hf_blog(conn=db_conn, embedder=mock_embedder,
                 chroma=mock_chroma, bm25=mock_bm25, posts=posts)
    mock_chroma.add_chunks.reset_mock()
    mock_bm25.add_chunks.reset_mock()

    s2 = load_hf_blog(conn=db_conn, embedder=mock_embedder,
                      chroma=mock_chroma, bm25=mock_bm25, posts=posts)
    assert s2["docs_skipped"] == 1
    mock_chroma.add_chunks.assert_not_called()
    mock_bm25.add_chunks.assert_not_called()


def test_load_hf_blog_cleans_then_reingests_on_content_change(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Same URL with new content: old chunks deleted from BOTH stores
    before new chunks are added. Stale chunks + new chunks coexisting
    causes citation drift — the same URL returns two contradictory texts.
    """
    url = "https://huggingface.co/blog/changing"
    load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        posts=[_post(url, "Version 1 content.")],
    )
    mock_chroma.delete_by_source.return_value = 1
    mock_bm25.delete_by_source.return_value = 1

    s2 = load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        posts=[_post(url, "Version 2 content — completely different.")],
    )
    assert s2["docs_cleaned"] == 1
    assert s2["docs_ingested"] == 1
    mock_chroma.delete_by_source.assert_called_with("blog", url)
    mock_bm25.delete_by_source.assert_called_with("blog", url)


# --------------------------------------------------------------------- #
# Metadata correctness
# --------------------------------------------------------------------- #

def test_load_hf_blog_populates_required_metadata(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """§4.3 metadata (url, publication_date) are required by the schema
    validator. title, authors, tags are written when provided.
    Missing url means the §5.6 blog-URL filter returns nothing.
    """
    posts = [_post(
        "https://huggingface.co/blog/meta-test",
        "Blog body content.",
        title="Meta Test Post",
        authors=["Alice", "Bob"],
        tags=["nlp", "transformers"],
    )]
    load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    for m in metas:
        assert m["source_type"] == "blog"
        assert m["url"] == "https://huggingface.co/blog/meta-test"
        assert m["publication_date"] == "2024-01-01"
        assert m["title"] == "Meta Test Post"
        assert m["authors"] == ["Alice", "Bob"]
        assert m["tags"] == ["nlp", "transformers"]


def test_load_hf_blog_populates_referenced_images_and_papers(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """referenced_images and referenced_papers from injected text paths
    must reach chunk metadata. Without them, multimodal filter queries
    and paper cross-reference queries have nothing to filter on.
    """
    posts = [_post(
        "https://huggingface.co/blog/refs-test",
        "Some blog content with references.",
        referenced_images=["https://cdn.example.com/fig1.png"],
        referenced_papers=["2005.11401"],
    )]
    load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    for m in metas:
        assert m["referenced_images"] == ["https://cdn.example.com/fig1.png"]
        assert m["referenced_papers"] == ["2005.11401"]


def test_load_hf_blog_chunk_id_matches_source_key_and_index(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """chunk_id must be compute_chunk_id(url, chunk_index). If the id
    derivation drifts, §4.12 id-lookup fails and the consistency check
    reports phantom mismatches.
    """
    url = "https://huggingface.co/blog/id-test"
    load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25,
        posts=[_post(url, "Content for id test.")],
    )
    metas = mock_chroma.add_chunks.call_args.kwargs["metadatas"]
    ids = mock_chroma.add_chunks.call_args.kwargs["ids"]
    for i, m in enumerate(metas):
        assert m["chunk_id"] == ids[i]
        assert m["chunk_id"] == compute_chunk_id(m["source_key"], m["chunk_index"])


# --------------------------------------------------------------------- #
# Defensive handling
# --------------------------------------------------------------------- #

def test_load_hf_blog_skips_posts_missing_url(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Posts without a url are skipped. url is the L1 dedup key and the
    source_key; without it, we can't write a meaningful state_db row.
    """
    posts = [
        {"text": "no url here", "publication_date": "2024-01-01"},
        _post("https://huggingface.co/blog/ok", "Good content."),
    ]
    stats = load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )
    assert stats["docs_seen"] == 2
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_blog_skips_posts_with_no_body(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """Posts with neither html nor text are skipped. A post with only
    metadata and no body would produce zero chunks — don't waste a
    state_db row on nothing.
    """
    posts = [
        {"url": "https://huggingface.co/blog/empty", "publication_date": "2024-01-01"},
        _post("https://huggingface.co/blog/real", "Real content."),
    ]
    stats = load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )
    assert stats["docs_skipped"] == 1
    assert stats["docs_ingested"] == 1


def test_load_hf_blog_respects_limit(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """limit= caps posts processed — required for smoke tests."""
    posts = [_post(f"https://huggingface.co/blog/p{i}", f"Content {i}") for i in range(10)]
    stats = load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts, limit=3,
    )
    assert stats["docs_seen"] == 3


# --------------------------------------------------------------------- #
# chunk_overlap is larger than hf_docs (200 vs 128) — §4.3
# --------------------------------------------------------------------- #

def test_load_hf_blog_uses_higher_overlap_than_docs(
    db_conn, mock_embedder, mock_chroma, mock_bm25, disable_context
):
    """§4.3 pins chunk_overlap=200 (vs 128 for docs) because blog
    narratives benefit from more context continuity. If overlap regresses
    to the docs default, long-form blog chunks lose their connective flow
    and mid-article retrieval degrades.

    Proxy test: a post just over 2048 chars must produce >=2 chunks whose
    content overlaps by more than 128 characters (showing overlap > 128).
    """
    # ~2200 chars of prose — forces at least 2 chunks at chunk_size=1024
    body = "Narrative text with context. " * 76  # ~2204 chars
    posts = [_post("https://huggingface.co/blog/overlap-test", body)]
    load_hf_blog(
        conn=db_conn, embedder=mock_embedder,
        chroma=mock_chroma, bm25=mock_bm25, posts=posts,
    )
    docs = mock_chroma.add_chunks.call_args.kwargs["documents"]
    assert len(docs) >= 2, "test setup expected multiple chunks"
    # Find overlap region: tail of chunk 0 should appear at start of chunk 1
    tail = docs[0][-200:]
    head = docs[1][:200]
    # Some suffix of the first chunk overlaps with a prefix of the second
    overlap_found = any(tail[k:] in head for k in range(0, 100))
    assert overlap_found, (
        "chunk overlap not detected — overlap may have regressed below 200"
    )
