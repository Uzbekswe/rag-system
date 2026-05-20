"""ChromaDB wrapper — persistent vector store for chunk embeddings (§4.12).

Single collection `hf_knowledge_hub` persisted under `settings.CHROMA_PATH`.
Cosine similarity (per §5.3 dense retrieval).

CRITICAL (Issue 1 fix): this module does NOT own the embedder. Callers
pass pre-computed embeddings. The embedder lives in `ingestion/embedder.py`
because §4.8 requires the *contextualized* text to be embedded while the
stored `documents` and BM25 tokens hold the *original* chunk_text. If the
store embedded its `documents` field, those would necessarily match,
bypassing contextual retrieval.

API surface:
  * `add_chunks(*, ids, documents, embeddings, metadatas)`
  * `delete_by_source(source_type, source_key) -> int`
  * `count() -> int`
  * `query(embedding, n_results, where=None) -> list[dict]`

Metadata serialization (write side):
  Chroma's metadata schema only accepts `str | int | float | bool`. Lists
  are JSON-encoded; None values are dropped. The read side returns Chroma
  values as-is — caller deserializes if it needs the original types.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb

from config import settings


def _serialize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Flatten a metadata dict for Chroma's storage constraints.

    Rules:
      * None     → drop (Chroma rejects nulls in some versions)
      * list/tuple → json.dumps() (no native list support)
      * bool/int/float/str → keep as-is
      * anything else → str() fallback (defensive; loaders shouldn't hit this)
    """
    out: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            out[key] = json.dumps(value)
        elif isinstance(value, (str, int, float, bool)):
            out[key] = value
        else:
            out[key] = str(value)
    return out


class ChromaStore:
    """Thin wrapper over `chromadb.PersistentClient`."""

    def __init__(
        self,
        path: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.path = Path(path) if path else settings.CHROMA_PATH
        self.collection_name = collection_name or settings.CHROMA_COLLECTION
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.path))
        # Cosine metric is required by §5.3 — bge-m3 vectors are L2-normalized
        # at the embedder, so cosine reduces to dot product. HNSW with cosine
        # is what ChromaDB's default config uses, but we pin it explicitly so
        # a Chroma upgrade can't silently change the distance function.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ----------------------------------------------------------------- #
    # Write path
    # ----------------------------------------------------------------- #
    def add_chunks(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add a batch of chunks. All four lists must be the same length.

        Validates pre-flight (Rule 12) so a malformed batch fails with a
        clear error rather than Chroma's lower-level diagnostic.
        """
        n = len(ids)
        if not (len(documents) == len(embeddings) == len(metadatas) == n):
            raise ValueError(
                f"add_chunks: list lengths must match. Got "
                f"ids={n}, documents={len(documents)}, "
                f"embeddings={len(embeddings)}, metadatas={len(metadatas)}"
            )
        if n == 0:
            return  # no-op on empty batch
        if any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("add_chunks: ids must be non-empty strings")
        if len(set(ids)) != n:
            raise ValueError("add_chunks: duplicate ids within batch")

        serialized = [_serialize_metadata(m) for m in metadatas]
        self._collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=serialized,
        )

    # ----------------------------------------------------------------- #
    # Delete (used by §4.9 L1 dedup on re-ingestion of changed docs)
    # ----------------------------------------------------------------- #
    def delete_by_source(self, source_type: str, source_key: str) -> int:
        """Delete all chunks for a (source_type, source_key) pair.

        Returns the number of chunks removed (for logging). Two round
        trips because Chroma's `delete(where=...)` doesn't return a
        count — this path is rare (only on doc-hash change), so the
        extra `get` is acceptable.
        """
        where = {"source_type": source_type, "source_key": source_key}
        matching = self._collection.get(where=where)
        count = len(matching["ids"])
        if count > 0:
            self._collection.delete(where=where)
        return count

    # ----------------------------------------------------------------- #
    # Counts (used by §4.12 startup consistency check)
    # ----------------------------------------------------------------- #
    def count(self) -> int:
        """Total chunks in the collection."""
        return self._collection.count()

    # ----------------------------------------------------------------- #
    # Read path (§5.3 dense retrieval)
    # ----------------------------------------------------------------- #
    def query(
        self,
        embedding: list[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine-similarity nearest-neighbor lookup.

        Returns a flat list of `{id, document, metadata, distance}` dicts
        (Chroma's native shape is `{"ids": [[...]], ...}` because it
        supports multi-query batches; we always query one at a time).
        """
        raw = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            where=where,
        )
        # Chroma returns parallel lists keyed by query index 0
        ids = raw["ids"][0]
        return [
            {
                "id": ids[i],
                "document": raw["documents"][0][i],
                "metadata": raw["metadatas"][0][i],
                "distance": raw["distances"][0][i],
            }
            for i in range(len(ids))
        ]


@lru_cache(maxsize=1)
def get_chroma_store() -> ChromaStore:
    """Process-wide ChromaStore singleton. HNSW index loads once."""
    return ChromaStore()
