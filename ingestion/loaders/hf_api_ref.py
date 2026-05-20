"""§4.6 — HF API Reference loader (Source 5 of 5).

Source: huggingface.co/docs — auto-generated API reference pages for
        each library (transformers, diffusers, datasets, peft, etc.)

Pipeline per §4.6:
  1. Crawl from index pages, walking the nav tree for API-pattern URLs.
     Uses ETag-based conditional GET on re-ingestion to skip unchanged pages.
  2. For each page: parse HTML with trafilatura + BeautifulSoup.
     Extract: method signature, parameter table (kept ATOMIC), returns
     block, code examples (fenced blocks).
  3. L1 dedup by URL.
  4. API-aware chunker (§4.6): each API entity → single chunk if ≤2048
     chars; otherwise split at "signature+params | examples+notes" boundary.
     Parameter table is NEVER split (worst retrieval failure for API queries).
  5. L2 intra-doc chunk-content dedup.
  6. Contextual enrichment (stub while flag is off — §4.8).
  7. Embed via bge-m3.
  8. Write to ChromaDB + bm25s + state_db.

Test injection: pass `pages` as an iterable of dicts:
  {"url": str, "html": str|None, "text": str|None,
   "library": str, "entity_type": str|None, "entity_name": str|None,
   "version": str|None}
If both `html` and `text` are present, `html` takes priority.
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

_SOURCE_TYPE = "api_ref"
_USER_AGENT = "hf-knowledge-hub-ingester/0.2 (research project)"
_REQUEST_INTERVAL_S = 1.0

# API entity chunk max per §4.6
_API_CHUNK_MAX = 2048

# Heuristic to detect the "examples / notes" split boundary in API pages.
# We look for a markdown heading that signals "examples" or "returns".
_EXAMPLES_BOUNDARY_RE = re.compile(
    r"^#{1,4}\s+(Examples?|Returns?|Usage|Notes?|See also)\s*$",
    re.MULTILINE | re.IGNORECASE,
)


# --------------------------------------------------------------------- #
# HTML parsing
# --------------------------------------------------------------------- #

def _extract_api_page(html: str) -> tuple[str, str | None, str | None]:
    """Parse an API reference HTML page.

    Returns:
        (markdown_text, entity_name, entity_type)

    The entity_name is extracted from the first <h1> or the first
    signature-like element. entity_type is inferred from structural clues
    ('class', 'function', 'method', etc.).

    Parameter tables are preserved as markdown pipe syntax; trafilatura
    keeps them when include_tables=True.
    """
    from bs4 import BeautifulSoup  # noqa: PLC0415
    import trafilatura  # noqa: PLC0415

    soup = BeautifulSoup(html, "html.parser")

    # Extract entity name from <h1> (API pages have one canonical entity).
    entity_name: str | None = None
    entity_type: str | None = None
    h1 = soup.find("h1")
    if h1:
        entity_name = h1.get_text(strip=True)

    # Infer entity_type from class attributes or content patterns.
    sig_block = soup.find(class_=re.compile(r"sig|signature|autodoc"))
    if sig_block:
        sig_text = sig_block.get_text()
        if "class " in sig_text:
            entity_type = "class"
        elif "(" in sig_text:
            entity_type = "function"

    text = trafilatura.extract(str(soup), include_tables=True) or ""
    return text.strip(), entity_name, entity_type


def _api_aware_split(text: str) -> list[str]:
    """Split an API page at the examples/returns boundary per §4.6.

    If the full text is ≤ _API_CHUNK_MAX, return it as one chunk.
    Otherwise split at the first 'Examples | Returns | Usage' heading.
    If no such heading exists, fall back to the markdown splitter.
    Parameter tables (pipe syntax) are atomic in split_markdown.
    """
    if len(text) <= _API_CHUNK_MAX:
        return [text]

    m = _EXAMPLES_BOUNDARY_RE.search(text)
    if m:
        part_a = text[:m.start()].strip()
        part_b = text[m.start():].strip()
        chunks: list[str] = []
        if part_a:
            chunks.append(part_a)
        if part_b:
            chunks.append(part_b)
        return chunks or [text]

    # Fallback: markdown splitter with API chunk max, no overlap
    # (API entities are self-contained; overlap adds nothing).
    return split_markdown(text, chunk_size=_API_CHUNK_MAX, chunk_overlap=0)


# --------------------------------------------------------------------- #
# Live crawler helpers (network path only)
# --------------------------------------------------------------------- #

# Base URLs for known HF library API reference sections.
_LIBRARY_ROOTS = {
    "transformers": "https://huggingface.co/docs/transformers/en/index",
    "diffusers":    "https://huggingface.co/docs/diffusers/en/index",
    "datasets":     "https://huggingface.co/docs/datasets/en/index",
    "peft":         "https://huggingface.co/docs/peft/en/index",
}

_API_URL_RE = re.compile(
    r"https://huggingface\.co/docs/([^/]+)/[^/]+/(?:api|package_reference)/[^\"'\s]+"
)


def _fetch_html_with_etag(
    url: str,
    etag_cache: dict[str, str],
) -> tuple[str | None, bool]:
    """Fetch URL with ETag-based conditional GET.

    Returns (html, is_new). is_new=False means the server returned 304
    (content unchanged) and we should skip this page.
    """
    import urllib.request  # noqa: PLC0415
    import urllib.error  # noqa: PLC0415

    headers = {"User-Agent": _USER_AGENT}
    if url in etag_cache:
        headers["If-None-Match"] = etag_cache[url]

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            etag = resp.headers.get("ETag")
            if etag:
                etag_cache[url] = etag
            return resp.read().decode("utf-8", errors="replace"), True
    except Exception as exc:  # noqa: BLE001
        # 304 Not Modified — urllib raises HTTPError for non-2xx
        if hasattr(exc, "code") and exc.code == 304:  # type: ignore[attr-defined]
            return None, False
        return None, True  # other errors: skip page


def _crawl_api_pages(
    libraries: list[str] | None = None,
    limit: int | None = None,
) -> Iterable[dict[str, Any]]:
    """Crawl HF docs and yield API reference page dicts."""
    import urllib.request  # noqa: PLC0415
    from bs4 import BeautifulSoup  # noqa: PLC0415

    roots = {k: v for k, v in _LIBRARY_ROOTS.items()
             if libraries is None or k in libraries}
    etag_cache: dict[str, str] = {}
    visited: set[str] = set()
    count = 0

    for library, root_url in roots.items():
        time.sleep(_REQUEST_INTERVAL_S)
        try:
            req = urllib.request.Request(root_url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                index_html = resp.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue

        soup = BeautifulSoup(index_html, "html.parser")
        api_links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if not href.startswith("http"):
                href = f"https://huggingface.co{href}"
            if _API_URL_RE.match(href) and href not in visited:
                api_links.add(href)

        for url in sorted(api_links):
            if limit is not None and count >= limit:
                return
            if url in visited:
                continue
            visited.add(url)
            time.sleep(_REQUEST_INTERVAL_S)
            html, is_new = _fetch_html_with_etag(url, etag_cache)
            if not is_new or html is None:
                continue
            count += 1
            yield {
                "url": url,
                "html": html,
                "library": library,
                "entity_type": None,
                "entity_name": None,
                "version": None,
            }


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

def load_hf_api_ref(
    *,
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    chroma: ChromaStore | None = None,
    bm25: BM25Store | None = None,
    pages: Iterable[dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Run the hf_api_ref ingestion pipeline. Returns a stats dict.

    Args:
        conn:      SQLite connection for state + cache.
        embedder:  Optional override; else `get_embedder()`.
        chroma:    Optional override; else `get_chroma_store()`.
        bm25:      Optional override; else `get_bm25_store()`.
        pages:     Iterable of page dicts. If None, crawls huggingface.co/docs
                   (requires network). Each dict: {url, html|text,
                   library, entity_type, entity_name, version}.
        limit:     Optional cap on pages processed.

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

    if pages is None:
        pages_iter: Iterable[dict[str, Any]] = _crawl_api_pages(limit=limit)
        effective_limit: int | None = None
    else:
        pages_iter = pages
        effective_limit = limit

    stats = _new_stats()

    for i, page in enumerate(pages_iter):
        if effective_limit is not None and i >= effective_limit:
            break
        stats["docs_seen"] += 1

        url = (page.get("url") or "").strip()
        library = (page.get("library") or "").strip()
        if not url or not library:
            stats["docs_skipped"] += 1
            continue

        # --- Resolve body text ---
        html = page.get("html")
        raw_text = page.get("text")
        entity_name = page.get("entity_name") or None
        entity_type = page.get("entity_type") or None

        if html:
            text, parsed_name, parsed_type = _extract_api_page(html)
            entity_name = entity_name or parsed_name
            entity_type = entity_type or parsed_type
        elif raw_text:
            text = raw_text.strip()
        else:
            stats["docs_skipped"] += 1
            continue

        if not text:
            stats["docs_skipped"] += 1
            continue

        # entity_name required for §4.11; fall back to URL tail if missing.
        if not entity_name:
            entity_name = url.rstrip("/").split("/")[-1]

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
            cleanup_stale_chunks(
                chroma, bm25,
                source_type=_SOURCE_TYPE, source_key=url,
            )
            stats["docs_cleaned"] += 1

        # --- API-aware split ---
        chunks = _api_aware_split(text)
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
        version = page.get("version") or None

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
                library=library,
                entity_name=entity_name,
                entity_type=entity_type,
                version=version,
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
