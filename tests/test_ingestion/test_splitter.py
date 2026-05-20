"""Tests for ingestion.chunking.splitter — §4.10 + §4.2 contract.

Each test pins one invariant. Docstrings explain WHY (Rule 9):
  * Atomicity: splitting a parameter table or code block ruins retrieval
    quality on the highest-value query type — exact API lookup.
  * Header prepending: structural context is free; missing it hurts
    retrieval on questions that don't restate the section name.
  * Robustness: `# print(x)` inside code is not a markdown header — the
    detector must respect atomic spans, or every code chunk gets a
    spurious "# print(x)" prefix.
"""
from __future__ import annotations

import pytest

from ingestion.chunking.splitter import (
    DEFAULT_MARKDOWN_SEPARATORS,
    split_markdown,
)


# --------------------------------------------------------------------- #
# Trivial inputs
# --------------------------------------------------------------------- #
def test_empty_text_returns_empty_list():
    """Empty input must not raise. Loaders may encounter blank documents
    after stripping boilerplate; they shouldn't have to guard the call.
    """
    assert split_markdown("") == []


def test_whitespace_only_returns_empty_list():
    """Same intent as the empty case: whitespace-only is semantically empty."""
    assert split_markdown("   \n\n\t  ") == []


def test_short_text_below_chunk_size_is_one_chunk():
    """When a document fits, return it whole. If we over-split tiny docs
    we destroy local context for no benefit.
    """
    text = "This is a short paragraph that fits in one chunk."
    chunks = split_markdown(text, chunk_size=1024)
    assert len(chunks) == 1
    assert text in chunks[0]


# --------------------------------------------------------------------- #
# Atomicity (the architecture's "single most important" splitter invariant)
# --------------------------------------------------------------------- #
def test_long_code_block_stays_atomic():
    """A code block 3x the chunk_size must land in ONE chunk. Splitting
    code mid-block is the most common retrieval-quality failure for the
    'how do I call this API' query class.
    """
    big_code = "```python\n" + "x = 1\n" * 500 + "```\n"  # ~3000 chars
    chunks = split_markdown(big_code, chunk_size=256)
    # The full fenced block must appear intact in some chunk
    assert any("```python" in c and c.rstrip().endswith("```") for c in chunks)
    # And it must not be split across multiple chunks
    chunks_with_fence_open = sum(1 for c in chunks if "```python" in c)
    assert chunks_with_fence_open == 1, "code fence appears in multiple chunks"


def test_long_pipe_table_stays_atomic():
    """A parameter table must land in one chunk. A half-table chunk is
    useless: the column meanings are gone.
    """
    table = (
        "| param | description |\n"
        "| --- | --- |\n"
        + "| x | a value |\n" * 200  # ~3200 chars
    )
    chunks = split_markdown(table, chunk_size=256)
    # The header row appears in exactly one chunk
    chunks_with_header = sum(1 for c in chunks if "| param | description |" in c)
    assert chunks_with_header == 1


def test_single_pipe_line_is_not_a_table():
    """A lone `|a|b|` line is not a table — it's text. If we treat it as
    a table we make atomic spans out of incidental pipe characters.
    """
    text = "Here is a sentence.\n\n| not | actually a table |\n\nMore prose follows."
    # Without atomic treatment, this should split normally if at all
    chunks = split_markdown(text, chunk_size=1024)
    # The whole thing fits in one chunk; the assertion is "doesn't crash
    # AND doesn't fragment". The point is the line doesn't get isolated
    # into its own table-chunk.
    assert len(chunks) == 1


def test_code_block_internal_hash_lines_not_treated_as_headers():
    """`# print(x)` inside a Python block must NOT be detected as an H1.
    Otherwise every code chunk gets a spurious `# print(x)` prepended,
    polluting retrieval.
    """
    text = (
        "# Real Heading\n\n"
        "Some intro text.\n\n"
        "```python\n"
        "# This is a code comment, not a heading\n"
        "x = 1\n"
        "```\n\n"
        "Closing prose."
    )
    chunks = split_markdown(text, chunk_size=1024)
    # No chunk should have "# This is a code comment" as a prepended prefix
    for c in chunks:
        # The line CAN appear (inside the code block); it must NOT appear
        # at the very start as a prepended header prefix.
        assert not c.startswith("# This is a code comment")


# --------------------------------------------------------------------- #
# Header prepending
# --------------------------------------------------------------------- #
def test_header_prepended_to_mid_section_chunk():
    """A chunk that starts mid-section must carry its section's heading
    as context. Without this, retrieval against 'how do I configure X'
    misses chunks that don't restate 'X' in their body text.
    """
    long_body = "Word " * 400  # ~2000 chars
    text = f"# Top Heading\n\n## Subsection\n\n{long_body}"
    chunks = split_markdown(text, chunk_size=512, chunk_overlap=0)
    assert len(chunks) >= 2, "test setup expected multiple chunks"
    # Every chunk after the first should carry both headers as prefix
    for c in chunks[1:]:
        assert "# Top Heading" in c
        assert "## Subsection" in c


def test_header_hierarchy_resets_when_shallower_heading_appears():
    """H1 → H2 → new H1: the new H1's section has no inherited H2.
    Without level-reset, prefixes would lie about structure.
    """
    text = (
        "# Section A\n\n"
        "## Sub A1\n\n"
        + ("a " * 500)
        + "\n\n"
        "# Section B\n\n"
        + ("b " * 500)
    )
    chunks = split_markdown(text, chunk_size=400, chunk_overlap=0)
    # Find a chunk whose body content is from section B
    section_b_chunks = [c for c in chunks if "b b b" in c]
    assert section_b_chunks, "test setup expected section B chunks"
    for c in section_b_chunks:
        assert "# Section B" in c
        assert "## Sub A1" not in c, "Sub A1 leaked into Section B's prefix"


def test_no_headers_no_prefix_added():
    """A doc without headings should not have a leading newline-newline
    artifact from an empty prefix join.
    """
    long_body = "Word " * 400
    chunks = split_markdown(long_body, chunk_size=512, chunk_overlap=0)
    assert len(chunks) >= 2
    for c in chunks:
        # No prefix means no leading "\n\n" added by _build_header_prefix
        assert not c.startswith("\n\n")


# --------------------------------------------------------------------- #
# Configurability
# --------------------------------------------------------------------- #
def test_custom_separators_are_honored():
    """Loaders override DEFAULT_MARKDOWN_SEPARATORS per source (§4.10).
    If the parameter is ignored, source-specific tuning has no effect.
    """
    # Force a separator that only matches "|||"
    text = ("part one" + "|||" + "part two" + "|||" + "part three") * 30
    chunks_default = split_markdown(text, chunk_size=200, chunk_overlap=0)
    chunks_custom = split_markdown(
        text, chunk_size=200, chunk_overlap=0, separators=["|||"]
    )
    # Custom separator splits cleanly at |||, default does not.
    # Test pins the contract that the parameter actually takes effect.
    assert chunks_default != chunks_custom


# --------------------------------------------------------------------- #
# Realistic mixed-content document
# --------------------------------------------------------------------- #
def test_mixed_document_preserves_all_atomic_regions():
    """Realistic markdown with prose + code + table: every atomic region
    must survive intact and headers must apply to every chunk.
    """
    text = (
        "# Tutorial\n\n"
        "## Setup\n\n"
        "First, install the package:\n\n"
        "```bash\n"
        "pip install transformers\n"
        "```\n\n"
        "## Configuration\n\n"
        "Parameters:\n\n"
        "| param | default | notes |\n"
        "| --- | --- | --- |\n"
        "| lr | 1e-4 | learning rate |\n"
        "| bs | 32 | batch size |\n\n"
        "## Usage\n\n"
        + ("Detailed usage discussion. " * 100)
    )
    chunks = split_markdown(text, chunk_size=400, chunk_overlap=50)

    # Atomic survivals
    assert sum(1 for c in chunks if "pip install transformers" in c) == 1
    assert sum(1 for c in chunks if "| param | default | notes |" in c) == 1
    # Top header reaches all chunks
    for c in chunks:
        assert "# Tutorial" in c


# --------------------------------------------------------------------- #
# Module surface
# --------------------------------------------------------------------- #
def test_default_separators_match_arch_section_4_2():
    """§4.2 pins the markdown separator list. If we silently change it,
    chunk boundaries shift and the §4.12 consistency-check counts move.
    """
    assert DEFAULT_MARKDOWN_SEPARATORS == [
        "\n## ", "\n### ", "\n\n", "\n```\n", "\n", " ",
    ]


def test_code_block_at_end_of_text_matches_mid_document_version():
    """REGRESSION: _find_code_blocks used to unconditionally add +1 to the
    closing-fence span end, which overshot when the fence was the final
    line of the text (no trailing newline to consume). That produced an
    end-of-text code chunk one byte shorter than the same block mid-doc,
    so L2 dedup missed them as duplicates.

    Surfaced while writing test_hf_docs.py::
    test_load_hf_docs_drops_intra_document_duplicate_chunks — required
    sandwiching both blocks with prose to avoid this very bug. After the
    fix, identical blocks must produce identical chunks regardless of
    position in the input.
    """
    code = "```python\nx = 1\n```"
    # Same code block mid-doc AND at end-of-string (no trailing newline)
    text = code + "\n\nSome prose follows.\n\n" + code
    chunks = split_markdown(text, chunk_size=1024, chunk_overlap=0)
    code_chunks = [c for c in chunks if "```python" in c]
    assert len(code_chunks) == 2, "test setup expected two code-block chunks"
    assert code_chunks[0] == code_chunks[1], (
        "code block at end-of-text differs from same block mid-doc — "
        "the _find_code_blocks span-end calculation has regressed."
    )
