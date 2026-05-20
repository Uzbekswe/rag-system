"""Markdown-aware splitter — §4.10 + §4.2.

Implements three requirements that interact:

  1. LangChain `RecursiveCharacterTextSplitter` for the actual splitting.
  2. Fenced code blocks and pipe tables are ATOMIC — never split mid-block.
     A parameter table cut in half is worse than a 3000-char chunk.
  3. Header-prepending pass — each chunk gets the nearest preceding H1...H6
     hierarchy prepended for structural context. Free and orthogonal to the
     §4.8 contextual-retrieval pass (which costs LLM calls).

Design: pre-segment the text into atomic + free spans. Run the splitter
only on free spans. Emit atomic spans as single chunks. Track each
emitted chunk's start position in the *original* text so the header
prepender knows which headings preceded it.

Public API: `split_markdown(text, *, chunk_size, chunk_overlap, separators)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Per §4.2 for hf_docs; other sources may override at call site.
DEFAULT_MARKDOWN_SEPARATORS: list[str] = [
    "\n## ", "\n### ", "\n\n", "\n```\n", "\n", " ",
]

_PIPE_TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


# --------------------------------------------------------------------- #
# Atomic-region detection
# --------------------------------------------------------------------- #
def _find_code_blocks(text: str) -> list[_Span]:
    """Spans of fenced code blocks (``` ... ```). State-machine on lines."""
    spans: list[_Span] = []
    char_pos = 0
    in_code = False
    code_start = 0
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            if not in_code:
                code_start = char_pos
                in_code = True
            else:
                # Close fence: end the span at the closing ``` itself —
                # do NOT include any following newline. The code-block
                # content is the fenced region; the newline after it is
                # a separator. Previously we added an unconditional +1
                # which (a) overshot when the closing ``` was the last
                # line of the text and (b) made mid-doc blocks one byte
                # longer than end-of-text blocks even with the overshoot
                # fixed, breaking L2 dedup of otherwise-identical blocks.
                # Normalizing to "always exclude trailing newline" makes
                # the same code block produce the same chunk text
                # regardless of position. Regression-tested below.
                spans.append(_Span(code_start, char_pos + len(line)))
                in_code = False
        char_pos += len(line) + 1
    # Unterminated fence → treat as atomic to end (defensive)
    if in_code:
        spans.append(_Span(code_start, len(text)))
    return spans


def _find_pipe_tables(text: str) -> list[_Span]:
    """Spans of markdown pipe tables — runs of >=2 consecutive `|...|` lines.

    Real markdown tables need header + separator at minimum, so we require
    >=2 newlines in a candidate span. A lone `|x|` line on its own is just
    text, not a table.
    """
    spans: list[_Span] = []
    char_pos = 0
    in_table = False
    table_start = 0
    for line in text.split("\n"):
        is_table_line = bool(_PIPE_TABLE_RE.match(line))
        if is_table_line and not in_table:
            in_table = True
            table_start = char_pos
        elif not is_table_line and in_table:
            if text[table_start:char_pos].count("\n") >= 2:
                spans.append(_Span(table_start, char_pos))
            in_table = False
        char_pos += len(line) + 1
    if in_table and text[table_start:].count("\n") >= 2:
        spans.append(_Span(table_start, len(text)))
    return spans


def _merge_spans(spans: list[_Span]) -> list[_Span]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: s.start)
    merged = [ordered[0]]
    for s in ordered[1:]:
        if s.start <= merged[-1].end:
            merged[-1] = _Span(merged[-1].start, max(merged[-1].end, s.end))
        else:
            merged.append(s)
    return merged


# --------------------------------------------------------------------- #
# Header detection + prepending
# --------------------------------------------------------------------- #
def _find_headers(
    text: str, atomic_spans: list[_Span]
) -> list[tuple[int, int, str]]:
    """Return (char_pos, level, line_text) for headers OUTSIDE atomic spans.

    Filtering by atomic spans prevents `# print(x)` inside a Python code
    block from being mistaken for an H1.
    """
    headers: list[tuple[int, int, str]] = []
    char_pos = 0
    for line in text.split("\n"):
        in_atomic = any(s.start <= char_pos < s.end for s in atomic_spans)
        if not in_atomic:
            m = _HEADER_RE.match(line)
            if m:
                headers.append((char_pos, len(m.group(1)), line))
        char_pos += len(line) + 1
    return headers


def _build_header_prefix(
    headers: list[tuple[int, int, str]], chunk_start: int
) -> str:
    """Build the H1...H6 prefix from headers strictly before chunk_start.

    A new shallower heading invalidates deeper headings under it — e.g.
    H1 → H2 → H1 means the second H1's section has no current H2.
    """
    nearest: dict[int, str] = {}  # level → header line
    for pos, level, line in headers:
        if pos < chunk_start:
            nearest[level] = line
            for deeper in [lvl for lvl in nearest if lvl > level]:
                del nearest[deeper]
        else:
            break
    if not nearest:
        return ""
    ordered = sorted(nearest.items())
    return "\n".join(line for _, line in ordered) + "\n\n"


# --------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------- #
def split_markdown(
    text: str,
    *,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
    separators: list[str] | None = None,
) -> list[str]:
    """Split markdown into chunks with atomicity and header prepending.

    Args:
      text: source markdown. Empty/whitespace input returns [].
      chunk_size: target chunk size in characters. Atomic spans may exceed.
      chunk_overlap: character overlap between adjacent chunks within a
        free span. Does not apply across the free → atomic boundary.
      separators: override the default markdown separator list.

    Returns:
      List of chunk strings with headers prepended.
    """
    if not text.strip():
        return []

    # 1. Find atomic regions (code blocks + pipe tables, merged)
    atomic = _merge_spans(_find_code_blocks(text) + _find_pipe_tables(text))

    # 2. Find headers OUTSIDE atomic regions
    headers = _find_headers(text, atomic)

    # 3. Pre-segment text into (start, end, is_atomic) tuples
    segments: list[tuple[int, int, bool]] = []
    cursor = 0
    for s in atomic:
        if cursor < s.start:
            segments.append((cursor, s.start, False))
        segments.append((s.start, s.end, True))
        cursor = s.end
    if cursor < len(text):
        segments.append((cursor, len(text), False))

    # 4. Splitter for free regions only
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators if separators is not None else DEFAULT_MARKDOWN_SEPARATORS,
        add_start_index=True,
        keep_separator=True,
    )

    # 5. Emit chunks with their start positions in the original text
    raw: list[tuple[str, int]] = []  # (content, start_pos_in_original)
    for seg_start, seg_end, is_atomic in segments:
        seg_text = text[seg_start:seg_end]
        if not seg_text.strip():
            continue
        if is_atomic:
            raw.append((seg_text, seg_start))
        else:
            for doc in splitter.create_documents([seg_text]):
                raw.append(
                    (
                        doc.page_content,
                        seg_start + doc.metadata.get("start_index", 0),
                    )
                )

    # 6. Header-prepend pass
    return [_build_header_prefix(headers, start) + content for content, start in raw]
