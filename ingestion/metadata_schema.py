"""Canonical data models for the ingestion pipeline.

Two primary types:
  RawDocument  — one source document before chunking (output of loaders)
  Chunk        — one chunk ready for embedding (output of splitters)

ChunkMetadata matches section 4.11 of SYSTEM_ARCHITECTURE_UPDATED.md exactly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal


SourceType = Literal["docs", "blog", "paper", "cookbook", "api_ref"]


@dataclass
class RawDocument:
    """A single source document before chunking."""

    text: str
    source_key: str        # unique within source_type namespace
    source_type: SourceType

    # Common optional fields
    title: str | None = None
    url: str | None = None
    language: str = "en"
    authors: list[str] = field(default_factory=list)
    publication_date: str | None = None
    tags: list[str] = field(default_factory=list)
    referenced_papers: list[str] = field(default_factory=list)

    # docs
    repo: str | None = None
    doc_path: str | None = None

    # paper
    arxiv_id: str | None = None
    categories: list[str] = field(default_factory=list)

    # api_ref
    library: str | None = None
    entity_type: str | None = None
    entity_name: str | None = None

    # cookbook
    notebook_path: str | None = None


@dataclass
class ChunkMetadata:
    """Per-chunk metadata — section 4.11 canonical schema."""

    # Universal
    chunk_id: str
    source_type: SourceType
    source_key: str
    ingested_at: str
    language: str
    chunk_index: int
    chunk_total: int
    content_hash: str
    has_situating_context: bool = False

    # Structural (populated by splitter)
    title: str | None = None
    headings: list[str] = field(default_factory=list)
    code_languages: list[str] = field(default_factory=list)
    has_table: bool = False
    has_equation: bool = False
    referenced_images: list[str] = field(default_factory=list)
    referenced_papers: list[str] = field(default_factory=list)

    # Source-specific
    repo: str | None = None
    doc_path: str | None = None
    url: str | None = None
    authors: list[str] = field(default_factory=list)
    publication_date: str | None = None
    tags: list[str] = field(default_factory=list)
    arxiv_id: str | None = None
    categories: list[str] = field(default_factory=list)
    library: str | None = None
    entity_type: str | None = None
    entity_name: str | None = None
    notebook_path: str | None = None


@dataclass
class Chunk:
    """A single chunk ready for embedding and storage."""

    text: str
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_chunk_id(source_key: str, chunk_index: int) -> str:
    """Stable, deterministic chunk ID: sha256(source_key + chunk_index)[:16]."""
    raw = f"{source_key}{chunk_index}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def make_content_hash(text: str) -> str:
    """MD5 of chunk text — used for document-level dedup (section 4.9)."""
    return hashlib.md5(text.encode()).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
