"""Canonical chunk metadata — §4.11.

Every chunk produced by any of the 5 loaders MUST populate this schema.
The class is intentionally flat (no nesting) to match the architecture
appendix line-for-line and to keep ChromaDB metadata writes trivial.

Design notes:
  * `extra="forbid"` — a typo'd field at the loader call site fails loud
    at ingestion (Rule 12), not silently at query time.
  * `chunk_id` is a computed field derived from `source_key + chunk_index`
    per §4.2 — the loader cannot pass it in, which removes a class of
    bugs where the id and its derivation drift apart.
  * Per-source required-field rules live in `_REQUIRED_BY_SOURCE` and run
    via a single `model_validator`. Loaders that forget a required field
    (e.g. `arxiv_id` on a paper) fail at construction with a clear error
    naming which fields are missing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

# Exported for loader imports — keeps source_type strings centralized.
SourceType = Literal["docs", "blog", "paper", "cookbook", "api_ref"]


# Per-source required-field contract. Drives _check_source_required().
# Universal fields are required by virtue of having no default; this map
# only enumerates the source-specific fields that become required once
# source_type is known.
_REQUIRED_BY_SOURCE: dict[SourceType, tuple[str, ...]] = {
    "docs":     ("repo", "doc_path"),
    "blog":     ("url", "publication_date"),
    "paper":    ("arxiv_id",),
    "cookbook": ("notebook_path",),
    "api_ref":  ("url", "library", "entity_name"),
}


def _now_iso() -> str:
    """ISO-8601 UTC, second resolution — matches schema.sql convention."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_chunk_id(source_key: str, chunk_index: int) -> str:
    """Stable per-chunk identifier — sha256(source_key::chunk_index)[:16].

    Public utility so loaders can compute chunk_ids BEFORE constructing a
    full ChunkMetadata (L2 dedup needs the id at that point). The class's
    computed_field delegates to this function — they always agree.

    The `::` separator prevents pathological collisions like
    (source_key='abc', chunk_index=12) vs (source_key='abc1', chunk_index=2).
    """
    material = f"{source_key}::{chunk_index}".encode("utf-8")
    return sha256(material).hexdigest()[:16]


class ChunkMetadata(BaseModel):
    """Canonical metadata for one chunk — §4.11."""

    model_config = ConfigDict(extra="forbid")

    # ---------------- universal ---------------- #
    source_type: SourceType
    source_key: str
    chunk_index: int = Field(ge=0)
    chunk_total: int = Field(ge=1)
    content_hash: str
    language: str = "en"
    ingested_at: str = Field(default_factory=_now_iso)
    has_situating_context: bool = False  # v0.2 — §4.8 flag

    # ---------------- structural ---------------- #
    title: str | None = None
    headings: list[str] = Field(default_factory=list)
    code_languages: list[str] = Field(default_factory=list)
    has_table: bool = False
    has_equation: bool = False
    referenced_images: list[str] = Field(default_factory=list)
    referenced_papers: list[str] = Field(default_factory=list)

    # ---------------- dedup (§4.9) ---------------- #
    # Both fields are referenced explicitly in §4.9 but missing from the
    # §4.11 appendix — adding here to resolve the spec inconsistency.
    also_appears_in: list[str] = Field(default_factory=list)  # L2 dup chunk_ids
    simhash: int | None = None                                # L3 64-bit hash

    # ---------------- source-specific ---------------- #
    # docs
    repo: str | None = None
    doc_path: str | None = None
    # blog, api_ref
    url: str | None = None
    # blog, paper, cookbook (shared optional metadata)
    authors: list[str] | None = None
    publication_date: str | None = None
    tags: list[str] | None = None
    # paper
    arxiv_id: str | None = None
    categories: list[str] | None = None
    # api_ref
    library: str | None = None
    entity_type: str | None = None
    entity_name: str | None = None
    version: str | None = None        # library version string, e.g. "4.40.0"
    # cookbook
    notebook_path: str | None = None

    # ---------------- derived ---------------- #
    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunk_id(self) -> str:
        """Stable per-chunk identifier — delegates to `compute_chunk_id`."""
        return compute_chunk_id(self.source_key, self.chunk_index)

    # ---------------- validation ---------------- #
    @model_validator(mode="after")
    def _check_source_required(self) -> "ChunkMetadata":
        """Per §4.11 — fields required for a given source must be set."""
        missing = [
            f for f in _REQUIRED_BY_SOURCE[self.source_type]
            if getattr(self, f) is None
        ]
        if missing:
            raise ValueError(
                f"source_type={self.source_type!r} requires fields {missing} "
                f"(see §4.11 — per-source required fields)"
            )
        if self.chunk_index >= self.chunk_total:
            raise ValueError(
                f"chunk_index ({self.chunk_index}) must be < "
                f"chunk_total ({self.chunk_total})"
            )
        return self
