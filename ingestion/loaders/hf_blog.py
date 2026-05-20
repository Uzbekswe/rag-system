"""§4.3 — HF Blog loader (Source 2 of 5).

Source: huggingface.co/blog — HTML pages indexed via RSS feed at
        huggingface.co/blog/feed.xml

Pipeline per §4.3:
  1. Fetch RSS feed → list of (url, title, pub_date, authors, tags)
  2. For each post: fetch HTML, parse with trafilatura (main content).
     BEFORE trafilatura, pre-scan HTML with BeautifulSoup to:
       * extract <img> alt texts → inline as "[Figure: <alt>]"
       * extract arxiv links    → referenced_papers list
  3. L1 dedup by URL against state_db.
  4. split_markdown(chunk_size=1024, chunk_overlap=200) per §4.3.
  5. L2 intra-doc chunk-content dedup.
  6. Contextual enrichment (stub while flag is off — §4.8).
  7. Embed via bge-m3.
  8. Write to ChromaDB + bm25s + state_db.

Test injection: pass `posts` as an iterable of dicts:
  {"url": str, "html": str|None, "text": str|None,
   "title": str|None, "authors": list[str]|None,
   "publication_date": str|None, "tags": list[str]|None}
If both `html` and `text` are present, `html` takes priority.
If neither is present the row is skipped.
"""
from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterable
from typing import Any

from ingestion.chunking.splitter import split_markdown
from ingestion.context import enrich
from ingestion.dedup import (
    ChunkDeduper,
    chunk_hash,
    cleanup_stale_chunks,
    compute_simhash,
    doc_hash,
    doc_needs_ingestion,
)
from ingestion.embedder import Embedder, get_embedder
from ingestion.metadata_schema import ChunkMetadata, compute_chunk_id
from storage.bm25_store import BM25Store, get_bm25_store
from storage.chroma_store import ChromaStore, get_chroma_store
from storage.state_db import upsert_ingested_document

_SOURCE_TYPE = "blog"
_RSS_URL = "https://huggingface.co/blog/feed.xml"
_REQUEST_INTERVAL_S = 2.0          # §4.3 rate limit: 1 req / 2s
_USER_AGENT = "hf-knowledge-hub-ingester/0.2 (research project)"

# Matches arxiv.org/abs/<id> or arxiv.org/pdf/<id> links.
_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")


# --------------------------------------------------------------------- #
# HTML parsing helpers
# --------------------------------------------------------------------- #

def _extract_from_html(html: str) -> tuple[str, list[str], list[str]]:
    """Parse raw blog post HTML.

    Returns:
        (markdown_text, referenced_images, referenced_papers)

    Steps:
      1. Pre-scan with BeautifulSoup: collect img alts + arxiv hrefs,
         then inline img placeholders so trafilatura sees them.
      2. trafilatura converts the (modified) HTML to clean markdown text.
    """
    from bs4 import BeautifulSoup  # noqa: PLC0415
    import trafilatura  # noqa: PLC0415

    soup = BeautifulSoup(html, "html.parser")

    # Collect referenced arxiv IDs from all hrefs.
    arxiv_ids: list[str] = []
    for tag in soup.find_all("a", href=True):
        m = _ARXIV_RE.search(tag["href"])
        if m:
            arxiv_ids.append(m.group(1))

    # Collect image URLs; inline meaningful alt text as "[Figure: <alt>]".
    image_urls: list[str] = []
    for img in soup.find_all("img"):
        src = img.get("src", "")
        alt = (img.get("alt") or "").strip()
        if src:
            image_urls.append(src)
        if alt and alt.lower() not in ("", "image", "figure"):
            img.replace_with(soup.new_string(f"[Figure: {alt}]"))
        else:
            img.decompose()

    # trafilatura for main-content extraction (removes nav, footer, ads).
    text = trafilatura.extract(str(soup), include_tables=True) or ""

    return text.strip(), image_urls, list(dict.fromkeys(arxiv_ids))


def _fetch_rss(url: str = _RSS_URL) -> list[dict[str, Any]]:
    """Fetch RSS feed and return a list of post metadata dicts.

    Each dict has keys: url, title, authors, publication_date, tags, html.
    html is None here — populated by the per-post fetch step.
    """
    import urllib.request  # noqa: PLC0415
    import xml.etree.ElementTree as ET  # noqa: PLC0415

    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()

    root = ET.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom", "dc": "http://purl.org/dc/elements/1.1/"}
    items = root.findall(".//item") or root.findall(".//atom:entry", ns)

    posts: list[dict[str, Any]] = []
    for item in items:
        def _text(tag: str) -> str | None:
            el = item.find(tag) or item.find(f"atom:{tag}", ns)
            return el.text.strip() if el is not None and el.text else None

        link_el = item.find("link") or item.find("atom:link", ns)
        post_url = (
            (link_el.text or link_el.get("href", "")).strip()
            if link_el is not None else None
        )
        if not post_url:
            continue

        pub_raw = _text("pubDate") or _text("published") or _text("updated")

        author_els = (
            item.findall("author")
            + item.findall("dc:creator", ns)
        )
        authors = []
        for el in author_els:
            name_el = el.find("name")
            val = (name_el.text if name_el is not None else el.text) or ""
            val = val.strip()
            if val:
                authors.append(val)

        tags = [
            (cat.get("term") or cat.text or "").strip()
            for cat in item.findall("category")
            if cat is not None
        ]

        posts.append({
            "url": post_url,
            "title": _text("title"),
            "authors": authors or None,
            "publication_date": pub_raw,
            "tags": [t for t in tags if t] or None,
            "html": None,
        })

    return posts


def _fetch_html(url: str) -> str | None:
    """Fetch a single blog post HTML."""
    import urllib.request  # noqa: PLC0415

    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------- #

def _new_stats() -> dict[str, int]:
    return {
        "docs_seen": 0,
        "docs_skipped": 0,
        "docs_cleaned": 0,
        "docs_ingested": 0,
        "chunks_added": 0,
        "chunks_dropped_l2_dedup": 0,
    }


# --------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------- #

def load_hf_blog(
    *,
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    chroma: ChromaStore | None = None,
    bm25: BM25Store | None = None,
    posts: Iterable[dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Run the hf_blog ingestion pipeline. Returns a stats dict.

    Args:
        conn:      SQLite connection for state + cache.
        embedder:  Optional override; else `get_embedder()`.
        chroma:    Optional override; else `get_chroma_store()`.
        bm25:      Optional override; else `get_bm25_store()`.
        posts:     Iterable of post dicts. If None, fetches RSS + HTML
                   from huggingface.co (requires network; tests inject list).
                   Each dict: {url, html|text, title, authors,
                               publication_date, tags}.
        limit:     Optional cap on posts processed.

    Returns:
        {docs_seen, docs_skipped, docs_cleaned, docs_ingested,
         chunks_added, chunks_dropped_l2_dedup}
    """
    if embedder is None:
        embedder = get_embedder()
    if chroma is None:
        chroma = get_chroma_store()
    if bm25 is None:
        bm25 = get_bm25_store()

    if posts is None:
        # Real network path: fetch RSS then each post HTML with rate-limiting.
        rss_posts = _fetch_rss()
        if limit is not None:
            rss_posts = rss_posts[:limit]

        def _live_posts() -> Iterable[dict[str, Any]]:
            for post in rss_posts:
                time.sleep(_REQUEST_INTERVAL_S)
                post["html"] = _fetch_html(post["url"])
                yield post

        posts_iter: Iterable[dict[str, Any]] = _live_posts()
        effective_limit: int | None = None  # already sliced above
    else:
        posts_iter = posts
        effective_limit = limit

    stats = _new_stats()

    for i, post in enumerate(posts_iter):
        if effective_limit is not None and i >= effective_limit:
            break
        stats["docs_seen"] += 1

        url = (post.get("url") or "").strip()
        if not url:
            stats["docs_skipped"] += 1
            continue

        # --- Resolve body text ---
        html = post.get("html")
        raw_text = post.get("text")

        if html:
            text, ref_images, ref_papers = _extract_from_html(html)
        elif raw_text:
            text = raw_text.strip()
            ref_images = post.get("referenced_images") or []
            ref_papers = post.get("referenced_papers") or []
        else:
            stats["docs_skipped"] += 1
            continue

        if not text:
            stats["docs_skipped"] += 1
            continue

        # --- L1 dedup ---
        h = doc_hash(text)
        needs, must_cleanup = doc_needs_ingestion(
            conn,
            source_type=_SOURCE_TYPE,
            source_key=url,
            content_hash=h,
        )
        if not needs:
            stats["docs_skipped"] += 1
            continue
        if must_cleanup:
            cleanup_stale_chunks(chroma, bm25, source_type=_SOURCE_TYPE, source_key=url)
            stats["docs_cleaned"] += 1

        # --- Split ---
        chunks = split_markdown(text, chunk_size=1024, chunk_overlap=200)
        if not chunks:
            stats["docs_skipped"] += 1
            continue
        chunk_total = len(chunks)

        # --- L2 dedup ---
        deduper = ChunkDeduper()
        kept: list[tuple[str, int, str, str]] = []
        for idx, chunk_text in enumerate(chunks):
            ch = chunk_hash(chunk_text)
            cid = compute_chunk_id(url, idx)
            if deduper.check(ch, cid):
                kept.append((chunk_text, idx, ch, cid))
            else:
                stats["chunks_dropped_l2_dedup"] += 1

        if not kept:
            upsert_ingested_document(
                conn, source_type=_SOURCE_TYPE, source_key=url,
                content_hash=h, chunk_count=0,
            )
            stats["docs_ingested"] += 1
            continue

        # --- Enrich + embed + metadata ---
        title = post.get("title") or None
        authors = post.get("authors") or None
        pub_date = post.get("publication_date") or None
        tags = post.get("tags") or None

        ids: list[str] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []

        for chunk_text, idx, ch, cid in kept:
            text_to_embed, was_enriched = enrich(chunk_text, text, conn=conn)
            embedding = embedder.embed(text_to_embed)
            sim = compute_simhash(chunk_text)

            meta = ChunkMetadata(
                source_type=_SOURCE_TYPE,
                source_key=url,
                chunk_index=idx,
                chunk_total=chunk_total,
                content_hash=ch,
                language="en",
                url=url,
                title=title,
                authors=authors,
                publication_date=pub_date,
                tags=tags,
                referenced_images=ref_images,
                referenced_papers=ref_papers,
                has_situating_context=was_enriched,
                simhash=sim,
                also_appears_in=deduper.get_also_appears(cid),
            )
            ids.append(meta.chunk_id)
            documents.append(chunk_text)
            embeddings.append(embedding)
            metadatas.append(meta.model_dump())

        # --- Write ---
        chroma.add_chunks(
            ids=ids, documents=documents,
            embeddings=embeddings, metadatas=metadatas,
        )
        bm25.add_chunks(ids=ids, documents=documents, metadatas=metadatas)
        upsert_ingested_document(
            conn, source_type=_SOURCE_TYPE, source_key=url,
            content_hash=h, chunk_count=len(ids),
        )
        stats["chunks_added"] += len(ids)
        stats["docs_ingested"] += 1

    return stats
