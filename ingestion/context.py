"""§4.8 contextual retrieval — stub for Phase 4.3.

Two paths driven by `settings.CONTEXTUAL_RETRIEVAL_ENABLED`:

  * Flag OFF (default during 4a–4h):
      `enrich()` is a pass-through. Loaders ship without any LLM
      dependency. `was_enriched` is always False.

  * Flag ON (after Phase 4.5 wiring):
      `enrich()` consults the SQLite `chunk_contexts` cache. A hit
      prepends the situating context per §4.8:

          contextualized_text = f"{situating_context}\\n\\n{chunk_text}"

      A MISS currently raises NotImplementedError — the real backend
      (OSS LLM via VESSL batch job) lands in 4.5c. This split lets the
      first loader (4g hf_docs) be validated end-to-end without any
      VESSL setup; the flag flips on at 4.5d.

The renamed file (was `contextual_retrieval.py`) per the Issue-4 decision.
`context_backends.py` is NOT created here — it joins the tree in 4.5c
alongside the first concrete backend implementation.
"""
from __future__ import annotations

import sqlite3

from config import settings
from ingestion.dedup import chunk_hash
from storage.state_db import get_chunk_context


def enrich(
    chunk_text: str,
    doc_text: str,
    *,
    conn: sqlite3.Connection,
) -> tuple[str, bool]:
    """Return `(text_to_embed, was_enriched)` per §4.8.

    Args:
        chunk_text: The chunk we want to embed.
        doc_text:   Full parent document text. Unused in stub mode, kept
                    in the signature so the API doesn't change when 4.5c
                    wires the real backend (§4.8 prompt template needs it).
        conn:       SQLite connection for cache read/write. Required even
                    in stub mode so the loader signature stays stable.

    Returns:
        `(text, was_enriched)` where `was_enriched=True` iff a situating
        context was prepended. Loader writes `was_enriched` to
        `ChunkMetadata.has_situating_context`.

    Raises:
        NotImplementedError: when the flag is on AND the cache misses.
            Means the LLM backend (4.5c) hasn't been implemented yet —
            keep the flag off until 4.5 ships.
    """
    if not settings.CONTEXTUAL_RETRIEVAL_ENABLED:
        return chunk_text, False

    content_hash = chunk_hash(chunk_text)
    model = settings.CONTEXTUAL_RETRIEVAL_LLM
    cached = get_chunk_context(
        conn,
        content_hash=content_hash,
        llm_model_version=model,
    )
    if cached is not None:
        return f"{cached}\n\n{chunk_text}", True

    raise NotImplementedError(
        "Contextual retrieval backend not wired yet (lands in 4.5c). "
        "Set CONTEXTUAL_RETRIEVAL_ENABLED=false in .env to run loaders "
        "in stub mode (this is the default), or complete Phase 4.5 first."
    )
