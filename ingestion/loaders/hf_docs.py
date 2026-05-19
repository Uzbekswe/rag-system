"""Loader for the m-ric/huggingface_doc Hub dataset (Source 1 — hf_docs).

Each row in the dataset has:
  text    — full markdown body of one documentation page
  source  — repo-relative path, e.g.
            "huggingface/transformers/docs/source/en/model_doc/bert.md"

The loader parses `source` into structured metadata (repo, doc_path, language)
and yields RawDocument objects ready for the MarkdownSplitter.

Architecture reference: section 4.2 of SYSTEM_ARCHITECTURE_UPDATED.md
"""

from __future__ import annotations

from collections.abc import Iterator

from datasets import load_dataset

from ingestion.metadata_schema import RawDocument


# ---------------------------------------------------------------------------
# Source key parsing
# ---------------------------------------------------------------------------

def _parse_source(source: str) -> dict[str, str | None]:
    """
    Decompose a dataset source path into (repo, doc_path, language).

    Expected format:
        {org}/{repo}/docs/source/{lang}/{path...}.md

    Examples:
        "huggingface/transformers/docs/source/en/model_doc/bert.md"
            → repo="transformers", language="en", doc_path="model_doc/bert"

        "huggingface/datasets/docs/source/en/package_reference/main_classes.md"
            → repo="datasets", language="en",
              doc_path="package_reference/main_classes"

    Falls back gracefully for paths that don't match the pattern.
    """
    parts = source.split("/")

    try:
        docs_idx = parts.index("docs")
    except ValueError:
        return {"repo": None, "language": "en", "doc_path": source}

    repo = parts[1] if len(parts) > 1 else None

    # Expected layout after the repo segment:
    #   docs / source / {lang} / {rest...}
    source_idx = docs_idx + 1
    if source_idx < len(parts) and parts[source_idx] == "source":
        lang_idx = source_idx + 1
        language = parts[lang_idx] if lang_idx < len(parts) else "en"
        path_parts = parts[lang_idx + 1 :]
    else:
        language = "en"
        path_parts = parts[docs_idx + 1 :]

    doc_path = "/".join(path_parts)
    if doc_path.endswith(".md"):
        doc_path = doc_path[:-3]

    return {"repo": repo, "language": language, "doc_path": doc_path}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_hf_docs(
    dataset_name: str = "m-ric/huggingface_doc",
    split: str = "train",
    cache_dir: str | None = None,
    max_docs: int | None = None,
) -> Iterator[RawDocument]:
    """
    Yield RawDocument objects from the HuggingFace documentation Hub dataset.

    Args:
        dataset_name: Hub dataset id (default: "m-ric/huggingface_doc").
        split: Dataset split to load (default: "train").
        cache_dir: Optional local cache directory for datasets.
        max_docs: If set, stop after this many documents (useful for smoke tests).

    Yields:
        RawDocument with source_type="docs" and all source-specific fields set.
    """
    ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)

    for i, row in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break

        source_key: str = row["source"]
        text: str = row["text"]

        parsed = _parse_source(source_key)

        yield RawDocument(
            text=text,
            source_key=source_key,
            source_type="docs",
            language=parsed["language"] or "en",
            repo=parsed["repo"],
            doc_path=parsed["doc_path"],
        )
