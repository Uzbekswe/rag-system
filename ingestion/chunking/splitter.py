"""Markdown-aware recursive text splitter.

Invariants enforced:
  1. Fenced code blocks (``` … ```) are never split mid-block.
  2. Pipe tables (GFM) are never split mid-table.
  3. The nearest ancestor header is prepended to every non-leading chunk that
     does not already start with a header — matches section 4.10 of the arch doc.
  4. Chunk IDs are deterministic: same (source_key, chunk_index) → same ID.

Design: LangChain's RecursiveCharacterTextSplitter does the heavy lifting on
splittable prose.  A pre-segmentation pass marks atomic regions (code blocks,
tables); those are never handed to the splitter and are kept intact.  A
post-merge pass fixes the rare case where the splitter still clips a code fence
(can happen when the fence marker itself is a separator boundary).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.metadata_schema import (
    Chunk,
    ChunkMetadata,
    RawDocument,
    make_chunk_id,
    make_content_hash,
    utc_now_iso,
)


# Ordered from coarsest to finest — matches architecture section 4.10.
_MD_SEPARATORS: list[str] = [
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n\n",
    "\n",
    " ",
    "",
]


@dataclass
class _Segment:
    text: str
    atomic: bool  # True → never hand to the recursive splitter


# ---------------------------------------------------------------------------
# Segmentation: split raw markdown into atomic / non-atomic regions
# ---------------------------------------------------------------------------

def _segmentize(text: str) -> list[_Segment]:
    """
    Walk the markdown line-by-line and emit _Segment objects.
    Fenced code blocks and GFM pipe tables are marked atomic.
    """
    segments: list[_Segment] = []
    lines = text.split("\n")
    prose_buf: list[str] = []
    code_buf: list[str] = []
    table_buf: list[str] = []
    in_code = False

    def _flush_prose() -> None:
        if prose_buf:
            segments.append(_Segment("\n".join(prose_buf), atomic=False))
            prose_buf.clear()

    def _flush_table() -> None:
        if table_buf:
            segments.append(_Segment("\n".join(table_buf), atomic=True))
            table_buf.clear()

    i = 0
    while i < len(lines):
        line = lines[i]

        # ── Code block handling ──────────────────────────────────────────
        if in_code:
            code_buf.append(line)
            # Closing fence: a line that is exactly ``` (optional trailing spaces)
            if re.fullmatch(r"```\s*", line):
                in_code = False
                _flush_prose()
                segments.append(_Segment("\n".join(code_buf), atomic=True))
                code_buf.clear()
            i += 1
            continue

        if line.startswith("```"):
            in_code = True
            _flush_table()
            _flush_prose()
            code_buf = [line]
            i += 1
            continue

        # ── Pipe table handling ──────────────────────────────────────────
        # A table starts when the current line begins with | and the next line
        # is a separator row (|---|---|).
        if (
            line.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[-| :]+\|", lines[i + 1])
        ):
            _flush_prose()
            while i < len(lines) and lines[i].startswith("|"):
                table_buf.append(lines[i])
                i += 1
            _flush_table()
            continue

        prose_buf.append(line)
        i += 1

    # Flush remainder
    if in_code and code_buf:
        # Unclosed fence — keep as atomic anyway
        _flush_prose()
        segments.append(_Segment("\n".join(code_buf), atomic=True))
    else:
        _flush_prose()

    return [s for s in segments if s.text.strip()]


# ---------------------------------------------------------------------------
# Structural metadata extraction
# ---------------------------------------------------------------------------

def _code_languages(text: str) -> list[str]:
    langs = re.findall(r"```(\w+)", text)
    return list(dict.fromkeys(langs))  # stable-deduplicate


def _has_pipe_table(text: str) -> bool:
    return bool(re.search(r"^\|.+\|", text, re.MULTILINE))


def _has_equation(text: str) -> bool:
    return "$$" in text or bool(re.search(r"\$[^$\n]+\$", text))


def _referenced_images(text: str) -> list[str]:
    return re.findall(r"!\[.*?]\((.*?)\)", text)


def _headings(text: str) -> list[str]:
    return re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE)


# ---------------------------------------------------------------------------
# MarkdownSplitter
# ---------------------------------------------------------------------------

class MarkdownSplitter:
    """
    Splits a RawDocument into Chunks with atomic code/table preservation
    and header-context prepending (section 4.10).
    """

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 128) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._lc = RecursiveCharacterTextSplitter(
            separators=_MD_SEPARATORS,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            keep_separator=True,
            is_separator_regex=False,
        )

    # ── Public API ────────────────────────────────────────────────────────

    def split(self, doc: RawDocument, ingested_at: str | None = None) -> list[Chunk]:
        """Split *doc* into Chunks; metadata populated from doc fields."""
        ts = ingested_at or utc_now_iso()
        raw = self._split_text(doc.text)
        raw = self._fix_broken_code_blocks(raw)
        raw = self._prepend_headers(raw)
        raw = [r for r in raw if r.strip()]

        total = len(raw)
        chunks: list[Chunk] = []
        for idx, text in enumerate(raw):
            meta = ChunkMetadata(
                chunk_id=make_chunk_id(doc.source_key, idx),
                source_type=doc.source_type,
                source_key=doc.source_key,
                ingested_at=ts,
                language=doc.language,
                chunk_index=idx,
                chunk_total=total,
                content_hash=make_content_hash(text),
                has_situating_context=False,
                title=doc.title,
                headings=_headings(text),
                code_languages=_code_languages(text),
                has_table=_has_pipe_table(text),
                has_equation=_has_equation(text),
                referenced_images=_referenced_images(text),
                referenced_papers=list(doc.referenced_papers),
                repo=doc.repo,
                doc_path=doc.doc_path,
                url=doc.url,
                authors=list(doc.authors),
                publication_date=doc.publication_date,
                tags=list(doc.tags),
                arxiv_id=doc.arxiv_id,
                categories=list(doc.categories),
                library=doc.library,
                entity_type=doc.entity_type,
                entity_name=doc.entity_name,
                notebook_path=doc.notebook_path,
            )
            chunks.append(Chunk(text=text, metadata=meta))
        return chunks

    # ── Internal split pipeline ───────────────────────────────────────────

    def _split_text(self, text: str) -> list[str]:
        """Pre-segment → split prose → reassemble preserving atomics."""
        segments = _segmentize(text)
        result: list[str] = []
        current_parts: list[str] = []
        current_len: int = 0

        def _flush() -> None:
            nonlocal current_len
            if current_parts:
                result.append("\n".join(current_parts))
            current_parts.clear()
            current_len = 0

        for seg in segments:
            if seg.atomic:
                seg_len = len(seg.text)
                sep_len = 1 if current_parts else 0  # "\n" joiner
                if current_len + sep_len + seg_len <= self.chunk_size:
                    current_parts.append(seg.text)
                    current_len += sep_len + seg_len
                else:
                    _flush()
                    # Atomic blocks that exceed chunk_size are kept whole anyway.
                    result.append(seg.text)
            else:
                sub_chunks = self._lc.split_text(seg.text) if seg.text.strip() else []
                for sub in sub_chunks:
                    sub_len = len(sub)
                    sep_len = 1 if current_parts else 0
                    if current_len + sep_len + sub_len <= self.chunk_size:
                        current_parts.append(sub)
                        current_len += sep_len + sub_len
                    else:
                        _flush()
                        current_parts.append(sub)
                        current_len = sub_len

        _flush()
        return result

    def _fix_broken_code_blocks(self, chunks: list[str]) -> list[str]:
        """
        Merge adjacent chunks if a chunk has an odd number of ``` fences,
        meaning the LangChain splitter cut inside a code block.
        """
        result: list[str] = []
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            while chunk.count("```") % 2 != 0 and i + 1 < len(chunks):
                i += 1
                chunk = chunk + "\n" + chunks[i]
            result.append(chunk)
            i += 1
        return result

    def _prepend_headers(self, chunks: list[str]) -> list[str]:
        """
        Walk chunks in order.  Track the last-seen header; prepend it to any
        subsequent chunk that does not itself start with a header.
        """
        if len(chunks) <= 1:
            return chunks

        result: list[str] = []
        active_header: str | None = None

        for i, chunk in enumerate(chunks):
            chunk_headers = re.findall(r"^#{1,6} .+$", chunk, re.MULTILINE)

            if i == 0:
                result.append(chunk)
            else:
                first_line = chunk.lstrip().split("\n")[0] if chunk.strip() else ""
                starts_with_header = bool(re.match(r"^#{1,6} ", first_line))
                if active_header and not starts_with_header:
                    result.append(f"{active_header}\n\n{chunk}")
                else:
                    result.append(chunk)

            if chunk_headers:
                active_header = chunk_headers[-1]

        return result
