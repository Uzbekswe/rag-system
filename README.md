# HF-RAG-SYSTEM

Production-grade Retrieval-Augmented Generation over the HuggingFace ecosystem.

## Week 1 — Ingestion Pipeline Complete

All five HuggingFace content sources are ingested, deduplicated, optionally enriched with
contextual retrieval, embedded (bge-m3), and written to both ChromaDB (dense) and bm25s (sparse).

### Sources

| Source | Loader | Content type |
|---|---|---|
| `hf_docs` | `ingestion/loaders/hf_docs.py` | HuggingFace documentation pages |
| `hf_blog` | `ingestion/loaders/hf_blog.py` | HuggingFace blog posts (HTML) |
| `hf_papers` | `ingestion/loaders/hf_papers.py` | arXiv paper abstracts |
| `hf_cookbook` | `ingestion/loaders/hf_cookbook.py` | Jupyter notebook recipes |
| `hf_api_ref` | `ingestion/loaders/hf_api_ref.py` | API reference pages (HTML) |

### Key design decisions

- **L1 dedup** (document-level): skip re-ingesting a URL / arXiv ID / path already recorded in `state_db`.
- **L2 dedup** (chunk-level): skip re-embedding a chunk whose content hash already exists in ChromaDB.
- **Contextual retrieval** (§4.8): optional LLM-generated situating context prepended to chunks before
  embedding. Off by default (`CONTEXTUAL_RETRIEVAL_ENABLED=false`). Three backends: `vessl_batch`
  (A100 vLLM), `ollama` (local), `gemini` (cloud). Context is cached in SQLite; only cache misses
  hit the backend.
- **Cell-boundary-aware chunking** for notebooks: chunks never split mid-cell.
- **API-aware splitting** for api_ref: parameter tables are atomic; splits occur at section boundaries
  (`## Examples`, `## Returns`, etc.).
- **§4.12 consistency**: `chroma.count() ≈ SUM(state_db.chunk_count) ≈ bm25.count()` within ±1%.

### Test suite

```
203 tests — all passing
```

### Running the ingestion pipeline

```bash
# Full ingestion (all 5 sources, no limit)
python ingestion/run_ingestion.py

# Partial run (specific sources, capped rows)
python ingestion/run_ingestion.py --sources hf_docs hf_blog --limit 100

# Smoke test (5 docs per source, end-to-end verification)
python scripts/smoke_test.py --source all --limit 5

# §4.12 consistency check
python scripts/consistency_check.py
```
