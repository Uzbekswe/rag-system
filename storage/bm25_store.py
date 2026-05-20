"""bm25s wrapper — sparse-retrieval index for chunk text (§4.12, §5.3).

Symmetric API to `chroma_store` for clean fusion-layer code (§5.4), with
two intentional differences:
  * `add_chunks` takes no `embeddings` — BM25 tokenizes the document
    text itself. The store stores the *original* chunk_text (not the
    contextualized version embedded into Chroma) per §4.8.
  * `query` returns `score` (BM25 relevance, higher = better) not
    `distance` (cosine, lower = better). Different field names prevent
    the §5.4 fusion step from silently using the wrong direction.

Persistence layout under `settings.BM25_INDEX_PATH.parent`:
  * bm25s save files (index.parquet, vocab.index.json, etc.) — created
    by `bm25s.BM25.save()`
  * `docs.json` — our side-channel mapping `doc_index → {id, document,
    metadata}`. bm25s only stores the term-document matrix; it has no
    notion of chunk_ids or original document text.

Metadata filtering (§5.6) is implemented as a Python post-filter over
×5 over-fetched results. bm25s has no native filtered search; the
post-filter is acceptable because BM25 retrieve is fast.

Persistence is automatic on every `add_chunks` / `delete_by_source` call
(symmetric to chroma_store). For 10K chunks each persist re-tokenizes the
corpus — acceptable at the spec's scale; revisit if ingestion gets slow.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import bm25s

from config import settings


class BM25Store:
    """Persistent BM25 index with side-channel for documents + metadata."""

    def __init__(self, index_path: Path | None = None) -> None:
        # BM25_INDEX_PATH points at a file inside the bm25s save dir.
        # The dir is what we actually manage.
        target = Path(index_path) if index_path else settings.BM25_INDEX_PATH
        self.dir = target.parent
        self.docs_file = self.dir / "docs.json"
        self.dir.mkdir(parents=True, exist_ok=True)

        # In-memory mirror of docs.json. The list index IS the bm25s
        # doc_index — keep them in lockstep at all times.
        self._docs: list[dict[str, Any]] = []
        self._id_index: dict[str, int] = {}
        self._retriever: bm25s.BM25 | None = None
        self._load_if_exists()

    # ----------------------------------------------------------------- #
    # Persistence
    # ----------------------------------------------------------------- #
    def _load_if_exists(self) -> None:
        """Load docs.json + bm25s index from disk if both are present."""
        if not self.docs_file.exists():
            return
        self._docs = json.loads(self.docs_file.read_text(encoding="utf-8"))
        self._id_index = {d["id"]: i for i, d in enumerate(self._docs)}
        if self._docs:
            self._retriever = bm25s.BM25.load(str(self.dir))

    def _persist(self) -> None:
        """Write docs.json and rebuild + save the bm25s index."""
        self.docs_file.write_text(
            json.dumps(self._docs, ensure_ascii=False), encoding="utf-8"
        )
        if not self._docs:
            self._retriever = None
            return
        corpus = [d["document"] for d in self._docs]
        # stemmer=None: technical content (`Trainer` ≠ "train"); stopwords
        # default is fine — they drop noise without hurting code-name matches.
        tokens = bm25s.tokenize(corpus, stemmer=None)
        self._retriever = bm25s.BM25()
        self._retriever.index(tokens)
        self._retriever.save(str(self.dir))

    # ----------------------------------------------------------------- #
    # Write path
    # ----------------------------------------------------------------- #
    def add_chunks(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add a batch of chunks. Persists immediately.

        Validates pre-flight (Rule 12) so a malformed batch fails with a
        clear error rather than a downstream tokenizer failure.
        """
        n = len(ids)
        if not (len(documents) == len(metadatas) == n):
            raise ValueError(
                f"add_chunks: list lengths must match. Got "
                f"ids={n}, documents={len(documents)}, metadatas={len(metadatas)}"
            )
        if n == 0:
            return
        if any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("add_chunks: ids must be non-empty strings")
        if len(set(ids)) != n:
            raise ValueError("add_chunks: duplicate ids within batch")
        # Cross-batch uniqueness — by §4.9 L1 contract, a re-ingestion of
        # changed content should have called delete_by_source first. If an
        # id collides here, it's a loader bug. Fail loud.
        collision = set(ids) & self._id_index.keys()
        if collision:
            raise ValueError(
                f"add_chunks: ids already present in index: {sorted(collision)}. "
                f"Call delete_by_source first if re-ingesting."
            )

        for cid, doc, meta in zip(ids, documents, metadatas):
            self._id_index[cid] = len(self._docs)
            self._docs.append({"id": cid, "document": doc, "metadata": meta})
        self._persist()

    # ----------------------------------------------------------------- #
    # Delete (§4.9 L1 dedup on doc-hash change)
    # ----------------------------------------------------------------- #
    def delete_by_source(self, source_type: str, source_key: str) -> int:
        """Remove all chunks for a (source_type, source_key). Returns count.

        Rebuilds the index from scratch — bm25s doesn't support row
        deletion, and the L1 dedup path is rare enough that O(N) is OK.
        """
        before = len(self._docs)
        self._docs = [
            d for d in self._docs
            if not (
                d["metadata"].get("source_type") == source_type
                and d["metadata"].get("source_key") == source_key
            )
        ]
        removed = before - len(self._docs)
        if removed > 0:
            # Rebuild id_index because positions shifted
            self._id_index = {d["id"]: i for i, d in enumerate(self._docs)}
            self._persist()
        return removed

    # ----------------------------------------------------------------- #
    # Counts (§4.12 startup consistency check)
    # ----------------------------------------------------------------- #
    def count(self) -> int:
        return len(self._docs)

    # ----------------------------------------------------------------- #
    # Read path (§5.3 sparse retrieval)
    # ----------------------------------------------------------------- #
    def query(
        self,
        query_text: str,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """BM25 retrieve + optional metadata post-filter.

        Returns `[{id, document, metadata, score}, ...]` sorted by score
        descending (BM25 convention — higher = more relevant). When
        `where` is provided, over-fetches ×5 before filtering so the
        result count is usually meaningful even on restrictive filters.
        """
        if not self._docs or self._retriever is None:
            return []
        k_initial = min(n_results * 5 if where else n_results, len(self._docs))
        tokens = bm25s.tokenize([query_text], stemmer=None)
        results, scores = self._retriever.retrieve(tokens, k=k_initial)

        out: list[dict[str, Any]] = []
        for idx, sc in zip(results[0], scores[0]):
            doc = self._docs[int(idx)]
            if where and not all(
                doc["metadata"].get(k) == v for k, v in where.items()
            ):
                continue
            out.append(
                {
                    "id": doc["id"],
                    "document": doc["document"],
                    "metadata": doc["metadata"],
                    "score": float(sc),
                }
            )
            if len(out) == n_results:
                break
        return out


@lru_cache(maxsize=1)
def get_bm25_store() -> BM25Store:
    """Process-wide BM25Store singleton. Index loads once."""
    return BM25Store()
