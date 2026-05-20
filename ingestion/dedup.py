"""Three-level deduplication per §4.9.

Level 1 — document level (cross-run, SQLite-backed):
    Before parsing a document, hash its raw content and compare against
    `ingested_documents`. Skip if unchanged; clean up old chunks if the
    source_key reappears with a different hash.

Level 2 — chunk level (per-run, in-memory):
    Within one ingestion run, drop chunks with identical content. The
    first occurrence is kept; subsequent occurrences' chunk_ids land in
    the first chunk's `also_appears_in` metadata so retrieval can still
    surface "this content also lives at <other_id>".

Level 3 — near-dup (post-ingestion, analytical):
    Each chunk carries a `simhash` value. A separate pass finds pairs
    with Hamming distance < 3 and flags them. This module supplies the
    compute + distance helpers; the cross-corpus comparison pass is a
    later script (4o consistency check).

Call sites:
    L1:   loaders, before `loader.parse(...)`
    L2:   loaders, inside the chunk loop
    L3:   loaders, when constructing ChunkMetadata
"""
from __future__ import annotations

import hashlib
import sqlite3
from typing import Protocol

from simhash import Simhash


# ===================================================================== #
# Level 1 — document level
# ===================================================================== #
def doc_hash(content: str) -> str:
    """MD5 hex of raw document content. §4.9 L1 specifies MD5 explicitly."""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def doc_needs_ingestion(
    conn: sqlite3.Connection,
    *,
    source_type: str,
    source_key: str,
    content_hash: str,
) -> tuple[bool, bool]:
    """Decide whether to ingest a document, and whether to clean first.

    Returns `(needs_ingest, needs_cleanup)` per §4.9 L1:

        unknown source        → (True,  False)   fresh ingest
        same source, same hash → (False, False)  skip — already current
        same source, diff hash → (True,  True)   stale: clean then re-ingest

    The two-bool return lets the caller orchestrate cleanup and ingestion
    as a single decision without two trips to the DB.
    """
    row = conn.execute(
        "SELECT content_hash FROM ingested_documents "
        "WHERE source_type = ? AND source_key = ?",
        (source_type, source_key),
    ).fetchone()
    if row is None:
        return (True, False)
    if row["content_hash"] == content_hash:
        return (False, False)
    return (True, True)


class _StoreLike(Protocol):
    """Duck type capturing the slice of chroma_store / bm25_store needed."""
    def delete_by_source(self, source_type: str, source_key: str) -> int: ...


def cleanup_stale_chunks(
    chroma_store: _StoreLike,
    bm25_store: _StoreLike,
    *,
    source_type: str,
    source_key: str,
) -> int:
    """Delete a source's chunks from BOTH stores. Returns count removed.

    Raises if the stores disagree on count — divergence means a prior
    ingestion partially failed and the indexes are inconsistent. Better
    to halt and investigate than to silently proceed past an integrity
    violation (Rule 12).
    """
    chroma_removed = chroma_store.delete_by_source(source_type, source_key)
    bm25_removed = bm25_store.delete_by_source(source_type, source_key)
    if chroma_removed != bm25_removed:
        raise RuntimeError(
            f"Cleanup count mismatch for {source_type}/{source_key}: "
            f"chroma removed {chroma_removed}, bm25 removed {bm25_removed}. "
            f"Stores have drifted — investigate before continuing."
        )
    return chroma_removed


# ===================================================================== #
# Level 2 — chunk level (per-run, in-memory)
# ===================================================================== #
def chunk_hash(text: str) -> str:
    """SHA-256 hex of chunk text. Used for L2 in-run dedup keying."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ChunkDeduper:
    """Per-run chunk-content deduper.

    Workflow:
        deduper = ChunkDeduper()
        kept = []
        for chunk_text, chunk_id, ... in produced_chunks:
            ch = chunk_hash(chunk_text)
            if deduper.check(ch, chunk_id):
                kept.append((chunk_text, chunk_id, ...))
            # else: dropped; its id is now in the first chunk's
            # also_appears_in via deduper.get_also_appears(first_id)
        for chunk in kept:
            chunk.metadata.also_appears_in = deduper.get_also_appears(chunk.id)
    """

    def __init__(self) -> None:
        # content_hash → first chunk_id seen with that content
        self._first_by_hash: dict[str, str] = {}
        # first chunk_id → list of dup chunk_ids that followed
        self._dup_ids: dict[str, list[str]] = {}

    def check(self, content_hash: str, chunk_id: str) -> bool:
        """Return True if this chunk is unique (keep), False if duplicate.

        Side effect on duplicate: the first chunk_id's also_appears_in
        list grows by this chunk's id. Call `get_also_appears(first_id)`
        after processing all chunks to retrieve the accumulated list.
        """
        if content_hash in self._first_by_hash:
            first = self._first_by_hash[content_hash]
            self._dup_ids.setdefault(first, []).append(chunk_id)
            return False
        self._first_by_hash[content_hash] = chunk_id
        return True

    def get_also_appears(self, chunk_id: str) -> list[str]:
        """Return accumulated duplicate chunk_ids that map to this chunk.

        Returns `[]` for chunks that had no dups. Safe to call for any id.
        """
        return list(self._dup_ids.get(chunk_id, []))


# ===================================================================== #
# Level 3 — simhash for near-dup detection
# ===================================================================== #
def compute_simhash(text: str) -> int:
    """64-bit simhash of chunk text. §4.9 L3.

    Stored in `ChunkMetadata.simhash`. Comparison pass (Hamming<3) is a
    separate analytical script — this module only supplies the compute.
    """
    return Simhash(text).value


def hamming_distance(a: int, b: int) -> int:
    """Bit-difference count between two simhash values.

    XOR + popcount is far faster than re-instantiating `Simhash` objects
    to call their `.distance()` method, which matters at 10K × 10K pair
    comparisons in the L3 cross-corpus pass.
    """
    return bin(a ^ b).count("1")
