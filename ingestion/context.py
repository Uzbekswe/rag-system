"""§4.8 contextual retrieval — real implementation (4.5c).

Public API
----------
enrich_chunks(chunks, full_document, conn, content_hashes, source_type)
    → list[str]   # enriched texts, same order as input chunks

    Batch function. Cache hits are served from SQLite without any LLM
    call. Cache misses are routed to the configured backend in a single
    batch call. Returns enriched texts for EMBEDDING ONLY — the caller
    must pass the ORIGINAL chunk text to the document stores (BM25,
    Chroma `documents`). Enriched text is never stored; only the LLM-
    generated situating context is cached in `chunk_contexts`.

enrich(chunk_text, doc_text, *, conn)
    → (text_to_embed, was_enriched)

    Per-chunk wrapper around enrich_chunks for backward compatibility
    with the 5 loaders. Calls enrich_chunks with a batch of 1.

Both functions respect CONTEXTUAL_RETRIEVAL_ENABLED: when the flag is
False (default in local dev and all unit tests), they are pass-throughs
that touch neither the cache nor the backend.

§4.8 prompt template (truncated to 8000 chars of full_document)
---------------------------------------------------------------
<document>{full_document[:8000]}</document>

Here is the chunk to situate:
<chunk>{chunk}</chunk>

Give a short succinct context (1-2 sentences) to situate this chunk
within the overall document for improving search retrieval. Answer only
with the context.

Failure handling
----------------
If the backend raises, that chunk's context defaults to "" (no prepend).
If the failure rate across the batch exceeds CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE
(default 5%), a RuntimeError is raised so the ingestion job surfaces the
problem rather than silently producing un-enriched embeddings.

High-value sources
------------------
source_type in {"paper", "api_ref"} with a non-Gemini backend triggers
a WARNING log — both these sources benefit most from high-quality context
generation. The warning does NOT override the user's backend setting.
"""
from __future__ import annotations

import logging
import sqlite3

from config import settings
from ingestion.context_backends import get_backend
from ingestion.dedup import chunk_hash
from storage.state_db import get_chunk_context, put_chunk_context

_LOG = logging.getLogger(__name__)

# §4.8 prompt template — full_document truncated to avoid token budget overrun.
_DOC_TRUNCATE = 8000
_PROMPT_TEMPLATE = (
    "<document>{doc}</document>\n\n"
    "Here is the chunk to situate:\n"
    "<chunk>{chunk}</chunk>\n\n"
    "Give a short succinct context (1-2 sentences) to situate this chunk "
    "within the overall document for improving search retrieval. "
    "Answer only with the context."
)

# Sources where retrieval quality justifies a warning when using a non-Gemini backend.
_HIGH_VALUE_SOURCES: frozenset[str] = frozenset({"paper", "api_ref"})


def _model_version() -> str:
    """Cache key component: LLM name + backend name, separated by '@'.

    Including the backend ensures that switching from VESSL to Gemini (or
    vice versa) invalidates existing cached contexts — different models
    produce different context quality, so old cached contexts shouldn't
    survive a backend change.
    """
    return f"{settings.CONTEXTUAL_RETRIEVAL_LLM}@{settings.CONTEXTUAL_RETRIEVAL_BACKEND}"


def enrich_chunks(
    chunks: list[str],
    full_document: str,
    conn: sqlite3.Connection,
    content_hashes: list[str],
    source_type: str = "docs",
) -> list[str]:
    """Enrich a batch of chunks with situating context per §4.8.

    Args:
        chunks:         Chunk texts to enrich. Must have same length as
                        content_hashes.
        full_document:  Parent document text. Truncated to 8000 chars in
                        the prompt to keep token budget bounded.
        conn:           SQLite connection for cache read/write.
        content_hashes: Pre-computed chunk_hash() values, one per chunk.
                        Callers already have these from the L2 dedup step.
        source_type:    Source type string (e.g. "docs", "paper"). Drives
                        the high-value-source warning.

    Returns:
        List of enriched texts (f"{context}\\n\\n{chunk}" or just chunk
        when no context). Same length and order as input chunks.

    Raises:
        RuntimeError: when the backend failure rate exceeds
                      settings.CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE.
    """
    if not settings.CONTEXTUAL_RETRIEVAL_ENABLED:
        return list(chunks)

    if len(chunks) != len(content_hashes):
        raise ValueError(
            f"chunks length ({len(chunks)}) must equal content_hashes length "
            f"({len(content_hashes)})"
        )

    model_ver = _model_version()
    doc_snippet = full_document[:_DOC_TRUNCATE]

    # --- Phase 1: check cache for every chunk ---
    # Sentinel: None means "cache miss, needs LLM call"
    contexts: list[str | None] = []
    miss_indices: list[int] = []   # indices into chunks[] that need backend

    for i, (chunk, h) in enumerate(zip(chunks, content_hashes)):
        cached = get_chunk_context(conn, content_hash=h, llm_model_version=model_ver)
        if cached is not None:
            contexts.append(cached)
        else:
            contexts.append(None)   # placeholder
            miss_indices.append(i)

    if not miss_indices:
        # All hits — return immediately, no backend call.
        return [f"{ctx}\n\n{chunk}" if ctx else chunk
                for ctx, chunk in zip(contexts, chunks)]

    # --- Phase 2: warn for high-value sources using a non-Gemini backend ---
    if (source_type in _HIGH_VALUE_SOURCES
            and settings.CONTEXTUAL_RETRIEVAL_BACKEND != "gemini"):
        _LOG.warning(
            "High-value source %r is using backend %r instead of 'gemini'. "
            "Consider setting CONTEXTUAL_RETRIEVAL_BACKEND=gemini for paper "
            "and api_ref sources to maximise context quality.",
            source_type,
            settings.CONTEXTUAL_RETRIEVAL_BACKEND,
        )

    # --- Phase 3: build prompts for cache misses and call backend ---
    miss_prompts = [
        _PROMPT_TEMPLATE.format(doc=doc_snippet, chunk=chunks[i])
        for i in miss_indices
    ]

    backend = get_backend(settings.CONTEXTUAL_RETRIEVAL_BACKEND)
    failure_count = 0
    generated: list[str] = []

    try:
        generated = backend.generate_contexts(miss_prompts)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning(
            "Contextual retrieval backend %r raised for batch of %d prompts: %s. "
            "Falling back to un-enriched chunks for the entire batch.",
            settings.CONTEXTUAL_RETRIEVAL_BACKEND,
            len(miss_prompts),
            exc,
        )
        generated = [""] * len(miss_prompts)
        failure_count = len(miss_prompts)

    # --- Phase 4: failure rate guard ---
    # Denominator is total chunks (cache hits + misses) — a high cache-hit
    # rate naturally absorbs isolated backend failures without halting.
    if failure_count == 0:
        # Count per-result failures if the backend returned a partial list
        # (shouldn't happen but be defensive).
        failure_count = sum(1 for ctx in generated if ctx == "")
    max_failures = settings.CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE * len(chunks)
    if failure_count > max_failures:
        pct = failure_count / len(chunks)
        raise RuntimeError(
            f"Contextual retrieval failure rate {pct:.0%} exceeds "
            f"{settings.CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE:.0%} threshold "
            f"({failure_count}/{len(chunks)} chunks failed)"
        )

    # --- Phase 5: store successful contexts + assemble result ---
    for list_idx, chunk_idx in enumerate(miss_indices):
        ctx = generated[list_idx] if list_idx < len(generated) else ""
        contexts[chunk_idx] = ctx
        if ctx:
            put_chunk_context(
                conn,
                content_hash=content_hashes[chunk_idx],
                llm_model_version=model_ver,
                situating_context=ctx,
            )

    return [
        f"{ctx}\n\n{chunk}" if ctx else chunk
        for ctx, chunk in zip(contexts, chunks)
    ]


# --------------------------------------------------------------------- #
# Per-chunk backward-compat wrapper (used by all 5 loaders)
# --------------------------------------------------------------------- #

def enrich(
    chunk_text: str,
    doc_text: str,
    *,
    conn: sqlite3.Connection,
) -> tuple[str, bool]:
    """Per-chunk wrapper around enrich_chunks — backward compat for loaders.

    Args:
        chunk_text: Chunk to enrich.
        doc_text:   Full parent document text.
        conn:       SQLite connection.

    Returns:
        (text_to_embed, was_enriched) where was_enriched is True iff a
        situating context was prepended.
    """
    h = chunk_hash(chunk_text)
    results = enrich_chunks([chunk_text], doc_text, conn, [h])
    enriched = results[0]
    return enriched, (enriched != chunk_text)
