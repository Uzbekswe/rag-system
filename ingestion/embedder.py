"""bge-m3 embedder — pre-computes vectors for the storage layer (§4.8, Issue 1 fix).

Lives in `ingestion/`, NOT `storage/`, because §4.8 requires the embedding
to see the *contextualized* text (situating_context + chunk_text) while
the stored `documents` and BM25 tokens must be the *original* chunk_text.
If the storage layer owned the embedder, those would necessarily be the
same string — bypassing contextual retrieval entirely.

Call pattern (§4.8):

    chunker → context.enrich (situating_context + chunk_text)
            → embedder.embed(enriched_text)
            → chroma_store.add_chunks(documents=chunk_text, embeddings=...)

Singleton via `get_embedder()` — the model is heavy (~2GB) and loads
once per process. The `Embedder` class is also directly constructible
for tests and for cases that want a non-default device.
"""
from __future__ import annotations

from functools import lru_cache
from typing import overload

from sentence_transformers import SentenceTransformer

from config import settings


class Embedder:
    """Thin wrapper over `SentenceTransformer`. Honors `settings.EMBEDDING_*`."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device or settings.EMBEDDING_DEVICE
        self.normalize = normalize
        self._model = SentenceTransformer(self.model_name, device=self.device)

        # Pin the dim contract — fail loud if model and config disagree
        # (Rule 12). Without this, a model swap silently writes wrong-dim
        # vectors to Chroma and every query returns garbage.
        actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim != settings.EMBEDDING_DIM:
            raise RuntimeError(
                f"Embedding dim mismatch: model {self.model_name!r} produces "
                f"{actual_dim}-dim vectors but settings.EMBEDDING_DIM = "
                f"{settings.EMBEDDING_DIM}. Update config or change model."
            )
        self._dim = actual_dim

    @property
    def dim(self) -> int:
        """Output vector dimensionality (verified to equal EMBEDDING_DIM)."""
        return self._dim

    @overload
    def embed(self, text: str) -> list[float]: ...
    @overload
    def embed(self, text: list[str]) -> list[list[float]]: ...
    def embed(self, text):
        """Embed one string → vector, or list of strings → list of vectors.

        Empty input: `[]` for an empty list, `ValueError` for an empty
        string (an empty string would yield a model-dependent garbage
        vector — fail loud, Rule 12).
        """
        is_single = isinstance(text, str)
        inputs = [text] if is_single else text
        if not inputs:
            return []
        if any(not isinstance(t, str) or not t for t in inputs):
            raise ValueError(
                "embed() requires non-empty strings; got empty or non-str input"
            )
        vectors = self._model.encode(
            inputs,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        out = [v.tolist() for v in vectors]
        return out[0] if is_single else out


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide Embedder singleton — bge-m3 loads only on first call.

    Tests can reset via `get_embedder.cache_clear()` to inject a mock
    constructed against patched `SentenceTransformer`.
    """
    return Embedder()
