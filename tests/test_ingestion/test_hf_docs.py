"""Tests for 4a: metadata schema, MarkdownSplitter, and hf_docs loader.

Unit tests run fully offline (datasets.load_dataset is mocked).
The integration test (marked `integration`) hits the real Hub.
"""

from __future__ import annotations

import hashlib
import re
from unittest.mock import MagicMock, patch

import pytest

from ingestion.chunking.splitter import (
    MarkdownSplitter,
    _code_languages,
    _has_equation,
    _has_pipe_table,
    _headings,
    _referenced_images,
    _segmentize,
)
from ingestion.loaders.hf_docs import _parse_source, load_hf_docs
from ingestion.metadata_schema import (
    Chunk,
    ChunkMetadata,
    RawDocument,
    make_chunk_id,
    make_content_hash,
    utc_now_iso,
)


# ============================================================================
# Fixtures
# ============================================================================

BERT_SOURCE = "huggingface/transformers/docs/source/en/model_doc/bert.md"
DATASETS_SOURCE = (
    "huggingface/datasets/docs/source/en/package_reference/main_classes.md"
)
FR_SOURCE = "huggingface/transformers/docs/source/fr/model_doc/bert.md"
PEFT_SOURCE = "huggingface/peft/docs/source/en/conceptual_guides/lora.md"


SIMPLE_MD = """\
## Introduction

This is a short intro paragraph that fits in one chunk.
"""

MULTIPART_MD = """\
## Section A

{prose_a}

## Section B

{prose_b}
""".format(
    prose_a="word " * 150,   # ~750 chars
    prose_b="word " * 150,
)

CODE_MD = """\
## Usage

Here is how to use the model:

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("bert-base-uncased")
output = model(**inputs)
```

After loading, call `model.eval()`.
"""

TABLE_MD = """\
## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| model_name | str | None | HuggingFace model id |
| device | str | cpu | Device to run on |
| batch_size | int | 32 | Batch size for inference |

See also the configuration guide.
"""

EQUATION_MD = """\
## Math

The loss is $L = -\\sum_i y_i \\log p_i$.

Or in display form:

$$
\\mathcal{L} = \\text{CrossEntropy}(y, \\hat{y})
$$
"""

IMAGE_MD = """\
## Architecture

![BERT architecture](https://example.com/bert.png)

The model has 12 transformer layers.
"""


def _make_doc(text: str, source_key: str = BERT_SOURCE) -> RawDocument:
    return RawDocument(
        text=text,
        source_key=source_key,
        source_type="docs",
        language="en",
        repo="transformers",
        doc_path="model_doc/bert",
    )


def _make_fake_dataset(rows: list[dict]) -> MagicMock:
    ds = MagicMock()
    ds.__iter__ = MagicMock(return_value=iter(rows))
    return ds


# ============================================================================
# metadata_schema helpers
# ============================================================================

class TestMakeChunkId:
    def test_deterministic(self):
        assert make_chunk_id("key", 0) == make_chunk_id("key", 0)

    def test_different_index(self):
        assert make_chunk_id("key", 0) != make_chunk_id("key", 1)

    def test_different_key(self):
        assert make_chunk_id("key_a", 0) != make_chunk_id("key_b", 0)

    def test_length(self):
        assert len(make_chunk_id("key", 0)) == 16

    def test_matches_manual_sha256(self):
        expected = hashlib.sha256(b"mykey3").hexdigest()[:16]
        assert make_chunk_id("mykey", 3) == expected


class TestMakeContentHash:
    def test_deterministic(self):
        assert make_content_hash("hello") == make_content_hash("hello")

    def test_different_text(self):
        assert make_content_hash("hello") != make_content_hash("world")

    def test_is_md5(self):
        expected = hashlib.md5(b"hello").hexdigest()
        assert make_content_hash("hello") == expected


# ============================================================================
# Source key parsing
# ============================================================================

class TestParseSource:
    def test_transformers_en(self):
        r = _parse_source(BERT_SOURCE)
        assert r["repo"] == "transformers"
        assert r["language"] == "en"
        assert r["doc_path"] == "model_doc/bert"

    def test_datasets_en(self):
        r = _parse_source(DATASETS_SOURCE)
        assert r["repo"] == "datasets"
        assert r["language"] == "en"
        assert r["doc_path"] == "package_reference/main_classes"

    def test_french(self):
        r = _parse_source(FR_SOURCE)
        assert r["language"] == "fr"
        assert r["repo"] == "transformers"

    def test_peft(self):
        r = _parse_source(PEFT_SOURCE)
        assert r["repo"] == "peft"
        assert r["doc_path"] == "conceptual_guides/lora"

    def test_no_docs_segment(self):
        r = _parse_source("some/random/path.md")
        assert r["repo"] is None
        assert r["doc_path"] == "some/random/path.md"
        assert r["language"] == "en"

    def test_strips_md_extension(self):
        r = _parse_source(BERT_SOURCE)
        assert not r["doc_path"].endswith(".md")


# ============================================================================
# Segmentizer
# ============================================================================

class TestSegmentize:
    def test_pure_prose_is_single_non_atomic(self):
        segs = _segmentize("Hello world\nThis is prose.")
        assert len(segs) == 1
        assert not segs[0].atomic

    def test_code_block_is_atomic(self):
        segs = _segmentize("Before\n```python\nx = 1\n```\nAfter")
        atomic = [s for s in segs if s.atomic]
        assert len(atomic) == 1
        assert "x = 1" in atomic[0].text

    def test_code_block_fences_included(self):
        segs = _segmentize("```python\nx = 1\n```")
        assert any("```python" in s.text and s.atomic for s in segs)

    def test_prose_before_and_after_code(self):
        segs = _segmentize("Before\n```python\nx = 1\n```\nAfter")
        non_atomic = [s for s in segs if not s.atomic]
        assert any("Before" in s.text for s in non_atomic)
        assert any("After" in s.text for s in non_atomic)

    def test_table_is_atomic(self):
        segs = _segmentize(TABLE_MD)
        atomic = [s for s in segs if s.atomic]
        assert len(atomic) == 1
        assert "model_name" in atomic[0].text

    def test_unclosed_code_block_treated_as_atomic(self):
        segs = _segmentize("Text\n```python\nx = 1\n# no closing fence")
        assert any(s.atomic for s in segs)

    def test_multiple_code_blocks(self):
        text = "A\n```python\ncode1\n```\nB\n```bash\ncode2\n```\nC"
        segs = _segmentize(text)
        assert sum(1 for s in segs if s.atomic) == 2


# ============================================================================
# Structural metadata extractors
# ============================================================================

class TestExtractors:
    def test_code_languages(self):
        assert _code_languages("```python\npass\n```\n```bash\nls\n```") == [
            "python",
            "bash",
        ]

    def test_code_languages_dedup(self):
        langs = _code_languages("```python\nfoo\n```\n```python\nbar\n```")
        assert langs == ["python"]

    def test_has_pipe_table_true(self):
        assert _has_pipe_table("| a | b |\n|---|---|")

    def test_has_pipe_table_false(self):
        assert not _has_pipe_table("No table here.")

    def test_has_equation_dollar(self):
        assert _has_equation("Loss is $L = x^2$.")

    def test_has_equation_display(self):
        assert _has_equation("$$\nL = x^2\n$$")

    def test_has_equation_false(self):
        assert not _has_equation("No math here.")

    def test_referenced_images(self):
        urls = _referenced_images("![alt](https://example.com/img.png)")
        assert urls == ["https://example.com/img.png"]

    def test_referenced_images_multiple(self):
        text = "![a](url1.png) and ![b](url2.png)"
        assert _referenced_images(text) == ["url1.png", "url2.png"]

    def test_headings(self):
        text = "## Section A\n\nSome text.\n\n### Subsection\n\nMore text."
        assert _headings(text) == ["Section A", "Subsection"]


# ============================================================================
# MarkdownSplitter
# ============================================================================

class TestMarkdownSplitterCodeBlocks:
    """Code blocks must never be split mid-block."""

    def test_code_block_intact_in_chunk(self):
        splitter = MarkdownSplitter(chunk_size=1024, chunk_overlap=128)
        doc = _make_doc(CODE_MD)
        chunks = splitter.split(doc)
        for chunk in chunks:
            # Every ``` must be balanced
            assert chunk.text.count("```") % 2 == 0, (
                f"Unbalanced code fence in chunk:\n{chunk.text}"
            )

    def test_large_code_block_kept_whole(self):
        # Code block larger than chunk_size should not be split
        big_code = "```python\n" + "x = 1\n" * 200 + "```"
        doc = _make_doc(f"## Usage\n\n{big_code}")
        splitter = MarkdownSplitter(chunk_size=256, chunk_overlap=32)
        chunks = splitter.split(doc)
        for chunk in chunks:
            assert chunk.text.count("```") % 2 == 0

    def test_code_language_in_metadata(self):
        splitter = MarkdownSplitter()
        doc = _make_doc(CODE_MD)
        chunks = splitter.split(doc)
        all_langs: list[str] = []
        for c in chunks:
            all_langs.extend(c.metadata.code_languages)
        assert "python" in all_langs

    def test_multiple_code_blocks(self):
        md = (
            "## A\n\n```python\ncode_a\n```\n\n"
            "## B\n\n```bash\necho hi\n```\n"
        )
        splitter = MarkdownSplitter(chunk_size=256, chunk_overlap=32)
        doc = _make_doc(md)
        chunks = splitter.split(doc)
        for chunk in chunks:
            assert chunk.text.count("```") % 2 == 0


class TestMarkdownSplitterTables:
    """Pipe tables must never be split mid-table."""

    def test_table_intact_in_chunk(self):
        splitter = MarkdownSplitter(chunk_size=512, chunk_overlap=64)
        doc = _make_doc(TABLE_MD)
        chunks = splitter.split(doc)
        # Find which chunk contains the table header
        table_chunks = [c for c in chunks if "model_name" in c.text]
        assert table_chunks, "Table row disappeared"
        for tc in table_chunks:
            # All rows of the table must be in the same chunk
            assert "batch_size" in tc.text, "Table was split across chunks"

    def test_table_metadata_flag(self):
        splitter = MarkdownSplitter()
        doc = _make_doc(TABLE_MD)
        chunks = splitter.split(doc)
        assert any(c.metadata.has_table for c in chunks)


class TestMarkdownSplitterHeaders:
    """Non-leading chunks that lack a header must have one prepended."""

    def test_header_prepended_to_second_chunk(self):
        splitter = MarkdownSplitter(chunk_size=300, chunk_overlap=32)
        doc = _make_doc(MULTIPART_MD)
        chunks = splitter.split(doc)
        assert len(chunks) >= 2
        # Every chunk after the first should start with or contain a header
        for chunk in chunks[1:]:
            text = chunk.text.strip()
            has_header = bool(re.match(r"^#{1,6} ", text))
            assert has_header, (
                f"No header prepended to non-leading chunk:\n{text[:120]}"
            )

    def test_chunk_already_starting_with_header_not_doubled(self):
        md = "## Intro\n\nSome text.\n\n## Next\n\nMore text."
        splitter = MarkdownSplitter(chunk_size=30, chunk_overlap=0)
        doc = _make_doc(md)
        chunks = splitter.split(doc)
        for chunk in chunks:
            lines = chunk.text.strip().split("\n")
            header_lines = [l for l in lines if re.match(r"^#{1,6} ", l)]
            # Should not have the same header appear twice at the start
            if len(header_lines) >= 2:
                assert header_lines[0] != header_lines[1]


class TestMarkdownSplitterChunkIds:
    """Chunk IDs must be stable and unique within a document."""

    def test_ids_are_stable(self):
        splitter = MarkdownSplitter()
        doc = _make_doc(CODE_MD)
        chunks_a = splitter.split(doc, ingested_at="2026-01-01T00:00:00+00:00")
        chunks_b = splitter.split(doc, ingested_at="2026-06-01T00:00:00+00:00")
        ids_a = [c.metadata.chunk_id for c in chunks_a]
        ids_b = [c.metadata.chunk_id for c in chunks_b]
        assert ids_a == ids_b

    def test_ids_unique_within_doc(self):
        splitter = MarkdownSplitter(chunk_size=300, chunk_overlap=32)
        doc = _make_doc(MULTIPART_MD)
        chunks = splitter.split(doc)
        ids = [c.metadata.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_total_consistent(self):
        splitter = MarkdownSplitter(chunk_size=300, chunk_overlap=32)
        doc = _make_doc(MULTIPART_MD)
        chunks = splitter.split(doc)
        total = chunks[0].metadata.chunk_total
        assert all(c.metadata.chunk_total == total for c in chunks)
        assert total == len(chunks)

    def test_chunk_index_sequential(self):
        splitter = MarkdownSplitter(chunk_size=300, chunk_overlap=32)
        doc = _make_doc(MULTIPART_MD)
        chunks = splitter.split(doc)
        assert [c.metadata.chunk_index for c in chunks] == list(range(len(chunks)))


class TestMarkdownSplitterMetadata:
    """All metadata fields from RawDocument are propagated to ChunkMetadata."""

    def test_source_fields_propagated(self):
        splitter = MarkdownSplitter()
        doc = RawDocument(
            text=SIMPLE_MD,
            source_key=BERT_SOURCE,
            source_type="docs",
            language="en",
            repo="transformers",
            doc_path="model_doc/bert",
        )
        chunks = splitter.split(doc)
        m = chunks[0].metadata
        assert m.source_type == "docs"
        assert m.source_key == BERT_SOURCE
        assert m.language == "en"
        assert m.repo == "transformers"
        assert m.doc_path == "model_doc/bert"

    def test_equation_metadata(self):
        splitter = MarkdownSplitter()
        chunks = splitter.split(_make_doc(EQUATION_MD))
        assert any(c.metadata.has_equation for c in chunks)

    def test_image_metadata(self):
        splitter = MarkdownSplitter()
        chunks = splitter.split(_make_doc(IMAGE_MD))
        urls = [u for c in chunks for u in c.metadata.referenced_images]
        assert "https://example.com/bert.png" in urls

    def test_content_hash_changes_with_text(self):
        splitter = MarkdownSplitter()
        doc_a = _make_doc("## A\n\nHello.")
        doc_b = _make_doc("## A\n\nWorld.")
        hash_a = splitter.split(doc_a)[0].metadata.content_hash
        hash_b = splitter.split(doc_b)[0].metadata.content_hash
        assert hash_a != hash_b

    def test_situating_context_default_false(self):
        splitter = MarkdownSplitter()
        chunks = splitter.split(_make_doc(SIMPLE_MD))
        assert all(not c.metadata.has_situating_context for c in chunks)

    def test_headings_extracted(self):
        splitter = MarkdownSplitter()
        chunks = splitter.split(_make_doc(MULTIPART_MD, source_key=BERT_SOURCE))
        all_headings = [h for c in chunks for h in c.metadata.headings]
        assert "Section A" in all_headings or "Section B" in all_headings


class TestMarkdownSplitterEdgeCases:
    def test_empty_text(self):
        splitter = MarkdownSplitter()
        doc = _make_doc("")
        chunks = splitter.split(doc)
        assert chunks == []

    def test_whitespace_only(self):
        splitter = MarkdownSplitter()
        doc = _make_doc("   \n\n   ")
        chunks = splitter.split(doc)
        assert chunks == []

    def test_single_short_doc(self):
        splitter = MarkdownSplitter()
        doc = _make_doc(SIMPLE_MD)
        chunks = splitter.split(doc)
        assert len(chunks) == 1
        assert "Introduction" in chunks[0].text

    def test_no_chunks_exceed_chunk_size_for_prose(self):
        chunk_size = 300
        splitter = MarkdownSplitter(chunk_size=chunk_size, chunk_overlap=32)
        doc = _make_doc(MULTIPART_MD)
        chunks = splitter.split(doc)
        for chunk in chunks:
            # Atomic blocks (code, table) may exceed; prose chunks must not
            has_atomic = chunk.text.count("```") > 0 or _has_pipe_table(chunk.text)
            if not has_atomic:
                assert len(chunk.text) <= chunk_size * 1.1, (
                    f"Prose chunk too long: {len(chunk.text)} > {chunk_size}"
                )


# ============================================================================
# hf_docs loader (mocked)
# ============================================================================

class TestHfDocsLoader:
    def _fake_row(self, source: str, text: str = "## Doc\n\nSome content.") -> dict:
        return {"source": source, "text": text}

    def test_yields_raw_documents(self):
        rows = [self._fake_row(BERT_SOURCE), self._fake_row(DATASETS_SOURCE)]
        fake_ds = _make_fake_dataset(rows)

        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs())

        assert len(docs) == 2
        assert all(isinstance(d, RawDocument) for d in docs)

    def test_source_type_is_docs(self):
        rows = [self._fake_row(BERT_SOURCE)]
        fake_ds = _make_fake_dataset(rows)
        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs())
        assert docs[0].source_type == "docs"

    def test_metadata_parsed_correctly(self):
        rows = [self._fake_row(BERT_SOURCE)]
        fake_ds = _make_fake_dataset(rows)
        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs())
        d = docs[0]
        assert d.repo == "transformers"
        assert d.language == "en"
        assert d.doc_path == "model_doc/bert"
        assert d.source_key == BERT_SOURCE

    def test_text_preserved(self):
        text = "## Hello\n\nWorld"
        rows = [self._fake_row(BERT_SOURCE, text=text)]
        fake_ds = _make_fake_dataset(rows)
        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs())
        assert docs[0].text == text

    def test_max_docs(self):
        rows = [self._fake_row(BERT_SOURCE) for _ in range(10)]
        fake_ds = _make_fake_dataset(rows)
        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs(max_docs=3))
        assert len(docs) == 3

    def test_dataset_called_with_correct_args(self):
        fake_ds = _make_fake_dataset([])
        with patch(
            "ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds
        ) as mock_load:
            list(load_hf_docs(dataset_name="m-ric/huggingface_doc", split="train"))
        mock_load.assert_called_once_with(
            "m-ric/huggingface_doc", split="train", cache_dir=None
        )

    def test_custom_dataset_name(self):
        fake_ds = _make_fake_dataset([])
        with patch(
            "ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds
        ) as mock_load:
            list(load_hf_docs(dataset_name="custom/dataset", split="test"))
        mock_load.assert_called_once_with(
            "custom/dataset", split="test", cache_dir=None
        )

    def test_loader_to_splitter_pipeline(self):
        """End-to-end: loader → splitter → chunks."""
        text = CODE_MD
        rows = [self._fake_row(BERT_SOURCE, text=text)]
        fake_ds = _make_fake_dataset(rows)
        with patch("ingestion.loaders.hf_docs.load_dataset", return_value=fake_ds):
            docs = list(load_hf_docs())

        splitter = MarkdownSplitter()
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(splitter.split(doc))

        assert all_chunks
        for chunk in all_chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.metadata.source_type == "docs"
            assert chunk.text.count("```") % 2 == 0


# ============================================================================
# Integration test (skipped unless --run-integration or -m integration)
# ============================================================================

@pytest.mark.integration
def test_integration_real_dataset_smoke():
    """Load 5 real rows from m-ric/huggingface_doc and split them."""
    docs = list(load_hf_docs(max_docs=5))
    assert len(docs) == 5

    splitter = MarkdownSplitter()
    for doc in docs:
        assert doc.source_type == "docs"
        assert doc.text
        chunks = splitter.split(doc)
        for chunk in chunks:
            assert chunk.text.count("```") % 2 == 0, "Broken code fence in real data"
        assert chunks
