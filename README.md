# HF Knowledge Hub — RAG System

A production-grade Retrieval-Augmented Generation system over the HuggingFace ecosystem
(Transformers, Diffusers, Datasets, PEFT, the Hub, the Cookbook, and the daily Papers feed).

**Status: Stopped at Week 1 / Ingestion complete. Not deployable.**

---

## Why this exists

This was a portfolio project to demonstrate production RAG engineering for Korean AI companies
(Naver, Kakao, Upstage, Samsung): not "did you call an LLM API," but "can you build a robust,
observable, evaluatable retrieval system you can defend in a design review."

The project was stopped by choice after Week 1 was complete. The ingestion and data foundation
are solid. The retrieval, generation, and serving layers were never implemented.

---

## What is actually built

### Engineering documents
- [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md) — full PRD: goals, use cases, success metrics, phasing, risks, timeline
- [`SYSTEM_ARCHITECTURE_UPDATED.md`](SYSTEM_ARCHITECTURE_UPDATED.md) — component design, data flow, schema decisions, deviation notes

Both documents are complete and portfolio-worthy on their own.

### Ingestion layer — fully implemented

**Config & schema**
- `config.py` — all settings env-overridable via pydantic-settings; VESSL, Gemini, Ollama, embedding, retrieval, multimodal knobs
- `storage/schema.sql` + `storage/state_db.py` — SQLite state DB: document registry, ingestion runs, traces, feedback table

**Storage backends**
- `storage/chroma_store.py` — ChromaDB persistent vector store wrapper
- `storage/bm25_store.py` — bm25s parquet-backed sparse index wrapper

**Metadata & chunking**
- `ingestion/metadata_schema.py` — canonical metadata dataclass for all 5 sources
- `ingestion/chunking/splitter.py` — MarkdownSplitter with code-block and table awareness
- `ingestion/chunking/notebook_chunker.py` — per-cell chunking for Jupyter notebooks

**Deduplication**
- `ingestion/dedup.py` — 3-level dedup: exact hash → SimHash near-duplicate → URL normalisation

**Source loaders — all 5 implemented**
- `ingestion/loaders/hf_docs.py` — HuggingFace Docs via `m-ric/huggingface_doc` dataset
- `ingestion/loaders/hf_blog.py` — HuggingFace Blog (HTML scrape + trafilatura)
- `ingestion/loaders/hf_papers.py` — daily Papers feed (abstract + metadata)
- `ingestion/loaders/hf_cookbook.py` — Cookbook repo (Jupyter notebooks)
- `ingestion/loaders/hf_apiref.py` — API reference pages

**Parsers**
- `ingestion/parsers/html_parser.py` — trafilatura + BeautifulSoup: extracts code blocks with language tags, tables to markdown pipe syntax, valid images, arxiv IDs from links, inlines figures as `[Figure: alt]`
- `ingestion/parsers/multimodal.py` — alt-text path live; VLM caption path stubbed for Phase 1.3
- `ingestion/parsers/notebook_parser.py` — nbformat cell extraction (markdown, code, outputs)
- `ingestion/parsers/pdf_parser.py` — pymupdf4llm wrapper for paper PDFs

**Contextual retrieval (§4.8)**
- `ingestion/contextual_retrieval.py` — three backends:
  - `VESSLBatchBackend` — Qwen2.5-7B-Instruct via vLLM offline batch on A100 (Phase 1 default)
  - `OllamaBackend` — local Ollama for development
  - `GeminiBackend` — Gemini Flash (original spec, now secondary)
- Batch enrichment: generates 80-token situating contexts per chunk, stores result in SQLite

**Orchestration**
- `ingestion/run_ingestion.py` — resumable orchestrator: load → parse → chunk → dedup → embed → store, with per-source progress in SQLite
- Consistency checker and VLM benchmark script included

**Tests**
- 88 tests in the main branch, all green
- Peak during development: 225 tests green (additional tests lived in feature branches)

---

## What is NOT built

Everything below is a placeholder file with a stub function returning `None` or `[]`.

| Layer | Files | Status |
|---|---|---|
| Dense retrieval | `retrieval/dense.py` | Stub |
| Sparse retrieval | `retrieval/sparse.py` | Stub |
| RRF fusion | `retrieval/fusion.py` | Stub |
| Reranker | `retrieval/reranker.py` | Stub |
| Metadata filter | `retrieval/metadata_filter.py` | Stub |
| Query router | `retrieval/router.py` | Stub |
| Result cache | `retrieval/cache.py` | Stub |
| LLM client (Gemini + Ollama fallback) | `generation/llm_client.py` | Stub |
| Prompt builder | `generation/prompt_builder.py` | Stub |
| Grounding + citation validator | `generation/grounding.py` | Stub |
| FastAPI `/ask` endpoint | `api/routes/ask.py` | Stub |
| FastAPI `/ask/stream` SSE endpoint | `api/routes/ask_stream.py` | Stub |
| Feedback, sources, trace routes | `api/routes/` | Stubs |
| RAGAS evaluation harness | `evaluation/run_ragas.py` | Stub |
| Docker / deployment | `docker-compose.yml` | Placeholder |

The system **cannot answer questions**. There is no working query path.

---

## Why it was stopped

Simply decided to stop here. Week 1 (ingestion) was the most complex engineering piece —
schema design, multi-source parsing, deduplication, contextual retrieval, the VESSL compute
deviation. That work is done and documented. Completing retrieval, generation, and serving
would have been more implementation than design, and the project had already demonstrated
what it set out to demonstrate.

---

## Stack

| Concern | Choice |
|---|---|
| Embeddings | `BAAI/bge-m3` (1024-dim, multilingual) |
| Vector store | ChromaDB (persistent on-disk) |
| Sparse index | bm25s (parquet-backed) |
| Contextual retrieval LLM | Qwen2.5-7B-Instruct via vLLM on VESSL A100 |
| Runtime LLM | Gemini 1.5 Flash (primary) + Ollama qwen2.5 (fallback) |
| Reranker | `BAAI/bge-reranker-v2-m3` (not wired up) |
| State DB | SQLite via `storage/state_db.py` |
| Config | pydantic-settings, fully env-overridable |
| Tests | pytest, 88 green |

---

## Setup (ingestion only)

```bash
git clone https://github.com/Uzbekswe/rag-system.git
cd rag-system
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# edit .env — set GOOGLE_API_KEY if using the Gemini contextual retrieval backend

python -m pytest          # 88 tests
```

To run ingestion:

```bash
export CONTEXTUAL_RETRIEVAL_ENABLED=false   # unless you have a VESSL or Ollama backend ready
python -m ingestion.run_ingestion --source hf_docs --limit 100
```

---

## Repo structure

```
ingestion/          loaders, parsers, chunkers, contextual retrieval, orchestrator
storage/            ChromaDB + BM25 + SQLite wrappers and schema
retrieval/          STUBS — not implemented
generation/         STUBS — not implemented
api/                STUBS — not implemented
evaluation/         STUBS — not implemented
tests/              88 passing tests (ingestion + storage)
config.py           central settings
PROJECT_BRIEF.md    full PRD
SYSTEM_ARCHITECTURE_UPDATED.md  technical design doc
```
