"""Tests for ingestion.metadata_schema — §4.11 contract.

Tests encode the contract every loader will rely on (Rule 9):
  * the 5 source types are the only legal values
  * source-specific required fields are actually required
  * chunk_id is deterministic and unique per (source_key, chunk_index)
  * structural invariants (index < total) are enforced
  * typo'd field names fail loud at construction time, not at query time

Each docstring states *why* the assertion matters — what fails downstream
if the behavior ever drifts.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from ingestion.metadata_schema import ChunkMetadata

# --------------------------------------------------------------------- #
# Per-source minimal-valid fixtures
# --------------------------------------------------------------------- #
# These are the *smallest* kwargs that successfully construct a
# ChunkMetadata for each source_type. Tests use these as a base and
# override one field at a time.
_MINIMAL: dict[str, dict] = {
    "docs": dict(
        source_type="docs",
        source_key="transformers/docs/source/en/model_doc/bert.md",
        chunk_index=0,
        chunk_total=3,
        content_hash="abc",
        repo="transformers",
        doc_path="model_doc/bert",
    ),
    "blog": dict(
        source_type="blog",
        source_key="https://huggingface.co/blog/lora",
        chunk_index=0,
        chunk_total=2,
        content_hash="def",
        url="https://huggingface.co/blog/lora",
        publication_date="2024-10-01",
    ),
    "paper": dict(
        source_type="paper",
        source_key="2310.06825",
        chunk_index=0,
        chunk_total=1,
        content_hash="ghi",
        arxiv_id="2310.06825",
    ),
    "cookbook": dict(
        source_type="cookbook",
        source_key="notebooks/en/advanced_rag.ipynb",
        chunk_index=0,
        chunk_total=5,
        content_hash="jkl",
        notebook_path="notebooks/en/advanced_rag.ipynb",
    ),
    "api_ref": dict(
        source_type="api_ref",
        source_key="https://huggingface.co/docs/transformers/main/en/main_classes/trainer",
        chunk_index=0,
        chunk_total=4,
        content_hash="mno",
        url="https://huggingface.co/docs/transformers/main/en/main_classes/trainer",
        library="transformers",
        entity_name="Trainer",
    ),
}


# --------------------------------------------------------------------- #
# 1. Each source_type constructs cleanly from minimal valid kwargs
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("source_type", list(_MINIMAL.keys()))
def test_minimal_construction_each_source_type(source_type):
    """All 5 §4.11 source_types must construct from their minimum required
    field set. If a source can't be instantiated, its loader is dead on
    arrival — nothing downstream can populate it.
    """
    m = ChunkMetadata(**_MINIMAL[source_type])
    assert m.source_type == source_type
    assert m.content_hash == _MINIMAL[source_type]["content_hash"]
    # Universal defaults applied
    assert m.language == "en"
    assert m.has_situating_context is False
    assert m.headings == []
    assert m.code_languages == []


# --------------------------------------------------------------------- #
# 2. Per-source required-field validation (Rule 12 — fail loud)
# --------------------------------------------------------------------- #
_SOURCE_REQUIRED = [
    ("docs",     "repo"),
    ("docs",     "doc_path"),
    ("blog",     "url"),
    ("blog",     "publication_date"),
    ("paper",    "arxiv_id"),
    ("cookbook", "notebook_path"),
    ("api_ref",  "url"),
    ("api_ref",  "library"),
    ("api_ref",  "entity_name"),
]


@pytest.mark.parametrize("source_type,missing_field", _SOURCE_REQUIRED)
def test_per_source_required_field_fails_loud(source_type, missing_field):
    """Omitting a source-specific required field must raise at construction.
    If this silently passes, a loader bug surfaces as a missing-metadata
    error at query time (much harder to trace) instead of at ingest time.
    """
    kwargs = dict(_MINIMAL[source_type])
    kwargs[missing_field] = None
    with pytest.raises(ValidationError) as exc:
        ChunkMetadata(**kwargs)
    # Error message names the missing field — debuggability matters
    assert missing_field in str(exc.value)


# --------------------------------------------------------------------- #
# 3. chunk_id is deterministic and stable across re-ingestion
# --------------------------------------------------------------------- #
def test_chunk_id_is_deterministic():
    """Same (source_key, chunk_index) → same chunk_id, always. §4.2 calls
    this property out explicitly: "stable across re-ingestions of the
    same content." If chunk_ids drift, dedup, citations, and the §4.12
    consistency check all break.
    """
    a = ChunkMetadata(**_MINIMAL["docs"])
    b = ChunkMetadata(**_MINIMAL["docs"])
    assert a.chunk_id == b.chunk_id


# --------------------------------------------------------------------- #
# 4. chunk_id changes with chunk_index (uniqueness across chunks)
# --------------------------------------------------------------------- #
def test_chunk_id_differs_per_chunk_index():
    """Within one document, every chunk needs a distinct id. If indices
    don't perturb the hash, Chroma writes overwrite each other and a
    multi-chunk document silently collapses to one row.
    """
    ids = {
        ChunkMetadata(**{**_MINIMAL["docs"], "chunk_index": i, "chunk_total": 3}).chunk_id
        for i in range(3)
    }
    assert len(ids) == 3


# --------------------------------------------------------------------- #
# 5. chunk_id changes with source_key (uniqueness across documents)
# --------------------------------------------------------------------- #
def test_chunk_id_differs_per_source_key():
    """Across documents, the same chunk_index must produce different ids.
    Otherwise document N's chunk 0 collides with document M's chunk 0.
    """
    a = ChunkMetadata(**{**_MINIMAL["docs"], "source_key": "transformers/a.md"})
    b = ChunkMetadata(**{**_MINIMAL["docs"], "source_key": "transformers/b.md"})
    assert a.chunk_id != b.chunk_id


# --------------------------------------------------------------------- #
# 6. chunk_index < chunk_total invariant
# --------------------------------------------------------------------- #
def test_chunk_index_must_be_strictly_less_than_total():
    """chunk_index is 0-based; chunk_total is the count. index == total
    means we're claiming a chunk past the end of the document. This
    invariant catches off-by-one errors at construction.
    """
    with pytest.raises(ValidationError):
        ChunkMetadata(**{**_MINIMAL["docs"], "chunk_index": 3, "chunk_total": 3})


# --------------------------------------------------------------------- #
# 7. Unknown source_type rejected (Literal enforces the §4.11 enum)
# --------------------------------------------------------------------- #
def test_unknown_source_type_rejected():
    """The 5 source_types in §4.11 are the only legal values. A typo'd
    or fabricated source_type must fail at construction so downstream
    retrieval can rely on the enum.
    """
    with pytest.raises(ValidationError):
        ChunkMetadata(**{**_MINIMAL["docs"], "source_type": "wiki"})


# --------------------------------------------------------------------- #
# 8. Universal field defaults
# --------------------------------------------------------------------- #
def test_universal_field_defaults_applied():
    """If we change a default by accident (e.g. has_situating_context
    flipping to True), the contextual-retrieval flag becomes meaningless
    and §4.8 cache hit rates lie. Pin the defaults explicitly.
    """
    m = ChunkMetadata(**_MINIMAL["docs"])
    assert m.language == "en"
    assert m.has_situating_context is False
    assert m.has_table is False
    assert m.has_equation is False
    assert m.referenced_images == []
    assert m.referenced_papers == []
    # §4.9 dedup field defaults — both must be empty/None for fresh chunks
    assert m.also_appears_in == []
    assert m.simhash is None
    # ingested_at auto-set to an ISO-8601 UTC string
    assert "T" in m.ingested_at
    assert m.ingested_at.endswith("+00:00")


# --------------------------------------------------------------------- #
# 9. Serialization includes chunk_id (storage layer relies on this)
# --------------------------------------------------------------------- #
def test_model_dump_includes_chunk_id():
    """`chroma_store.add_chunks` will serialize metadata via model_dump().
    If chunk_id is not in the dump, the id round-trip from Chroma back
    to the loader breaks.
    """
    m = ChunkMetadata(**_MINIMAL["docs"])
    dumped = m.model_dump()
    assert "chunk_id" in dumped
    assert dumped["chunk_id"] == m.chunk_id


# --------------------------------------------------------------------- #
# 10. chunk_id is exactly 16 hex chars per §4.2
# --------------------------------------------------------------------- #
def test_chunk_id_length_is_16_hex():
    """§4.2 specifies `sha256(...)[:16]` — 16 hex chars. If we change
    the slice, every existing chunk_id in Chroma becomes unfindable
    because their old ids no longer regenerate.
    """
    m = ChunkMetadata(**_MINIMAL["docs"])
    assert len(m.chunk_id) == 16
    assert all(c in "0123456789abcdef" for c in m.chunk_id)


# --------------------------------------------------------------------- #
# 11. extra='forbid' catches loader-side typos
# --------------------------------------------------------------------- #
def test_unknown_field_rejected_at_construction():
    """A loader passing `repository=` instead of `repo=` would silently
    drop the value without `extra="forbid"`. With it on, the typo fails
    at construction time — much easier to trace.
    """
    with pytest.raises(ValidationError):
        ChunkMetadata(**{**_MINIMAL["docs"], "repository": "transformers"})
