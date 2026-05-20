# HF Knowledge Hub — System Architecture

| Field | Value |
|---|---|
| Project | HF Knowledge Hub |
| Version | 0.2 (build-ready) |
| Status | Pre-build, design phase — ready to implement |
| Date | 2026-05-18 |
| Document owner | ML/AI Engineering |
| Document type | System Architecture Document |
| Related documents | `PROJECT_BRIEF.md` |
| Supersedes | v0.1 |

---

## 1. Overview

This document specifies the end-to-end architecture of HF Knowledge Hub, a multi-source RAG system over the HuggingFace ecosystem. The pipeline has two distinct phases. The first is an **offline ingestion pipeline** that loads content from five heterogeneous sources, normalizes and chunks it, extracts multimodal content where present, attaches structured metadata, generates a per-chunk situating context (Anthropic-style contextual retrieval), deduplicates against prior ingestions, and writes to two parallel indexes (a dense vector store and a sparse BM25 index). The second is an **online query pipeline** that accepts a user question, optionally serves it from a semantic cache, classifies the query intent to choose a retrieval policy, retrieves candidates from both indexes, fuses and reranks them, constructs a grounded prompt, generates an answer via the primary LLM (with a local fallback), and returns the answer with citations through a FastAPI service — all under a unified request-level trace.

The design prioritizes correctness of ingestion and retrieval over cleverness in the generation step. The hardest engineering problem in this system is not the LLM call — that is a single HTTP request. The hard problem is reliably extracting, structuring, and indexing content across five formats while preserving the modalities the user will ultimately ask about. Sections 4 and 5 are correspondingly the most detailed.

This version (0.2) integrates the design improvements identified in the architectural review: contextual retrieval at ingestion, a semantic query cache, a rule-based query router, reranker optimizations, and a first-class observability section. The Phase 2 backlog (Section 12) explicitly documents the production-hardening work intentionally deferred at this scale.

## 2. Tech stack summary

| Layer | Component | Choice | Rationale |
|---|---|---|---|
| Language | Runtime | Python 3.11 | Mature ecosystem for ML serving |
| Ingestion orchestration | Pipeline | Plain Python + `tqdm` | No need for Airflow at 10K-chunk scale |
| Document parsing (HTML) | Parser | `trafilatura` + `BeautifulSoup` | Strong main-content extraction |
| Document parsing (PDF) | Parser | `pymupdf4llm` | Preserves headings, tables, layout |
| Document parsing (notebooks) | Parser | `nbformat` + custom cell handler | Native, no conversion artifacts |
| Image captioning | VLM | Gemini Flash (or local `Qwen2-VL-2B`) | Decision deferred to Week 1 benchmark |
| Contextual retrieval | LLM | Gemini 1.5 Flash | One-shot per chunk at ingestion (~$1 total) |
| Chunking | Splitter | `RecursiveCharacterTextSplitter` (language-aware) | Battle-tested, code-aware |
| Embedding | Model | `BAAI/bge-m3` | Strong multilingual, dense + sparse + colbert outputs |
| Vector store | DB | ChromaDB (persistent) | Production-ready at <1M vectors, simple ops, zero-cost |
| Sparse index | Engine | `bm25s` over disk-backed parquet | 10-100x faster than `rank-bm25`, drop-in replacement |
| Reranker | Model | `BAAI/bge-reranker-v2-m3` (FP16, batched) | Cross-encoder, multilingual, M-series-friendly |
| Query cache | Store | In-memory dict + cosine similarity | Sub-millisecond hit, <100MB at full corpus |
| Query router | Classifier | Rule-based + entity detector | Routes API/conceptual/paper/synthesis queries |
| Primary LLM | API | `gemini-1.5-flash` via Google AI Studio | Free tier, 1M context, fast |
| Fallback LLM | Local | `qwen2.5` via Ollama | Already running on dev machine |
| Serving | Framework | FastAPI + `uvicorn` | Async, SSE-native, OpenAPI free |
| Tracing | Logger | Structured JSON via `structlog` | Per-request stage spans, queryable trace store |
| Evaluation | Harness | RAGAS | Industry standard, integrates with LangChain |
| Ingestion state | Store | SQLite (with startup consistency check) | Trivial setup, sufficient for one-machine |
| Containerization | Tool | Docker + Compose | Already familiar from prior projects |

## 3. High-level architecture

The system is organized into four logical components: **Ingestion**, **Storage**, **Retrieval**, and **Generation/Serving**. Ingestion runs offline (manually or scheduled). Storage is the durable state shared between offline and online paths. Retrieval and Generation/Serving run online inside the FastAPI process. A unified **tracing layer** spans every online stage.

```
                ┌──────────────────── OFFLINE ─────────────────────┐
                │                                                  │
HF Docs ──┐                                                        │
HF Blog ──┤                                                        │
HF Papers─┼──► [Loaders] ─► [Parsers/Extractors] ─► [Chunker]      │
Cookbook ─┤                       │                    │           │
API Ref ──┘                       ▼                    ▼           │
                            [Image VLM]   [Contextual retrieval]   │
                                  │                    │           │
                                  ▼                    ▼           │
                                  └──►[Embedder bge-m3]            │
                                            │                      │
                                            ▼                      │
                            [Dedup filter] ─► [ChromaDB] [BM25s]   │
                                                  │       │        │
                └─────────────────────────────────┼───────┼────────┘
                                                  │       │
                ┌─────────────── ONLINE ──────────┼───────┼────────┐
                │                                 ▼       ▼        │
                │  User Query ──► [Semantic Cache]  ─(hit)──► resp │
                │       │              │                           │
                │       │           (miss)                         │
                │       ▼              ▼                           │
                │  [Query Router] ──► [Hybrid Retriever (Dense +   │
                │                      BM25 + RRF)] ──► [Reranker] │
                │                                          │       │
                │                                          ▼       │
                │  ──► [Prompt builder] ──► [LLM: Gemini / Ollama] │
                │              │                       │           │
                │              ▼                       ▼           │
                │  [Trace store] ◄──── [FastAPI /ask, /stream]     │
                │       ▲                                          │
                │       └─── all stages emit spans                 │
                │                                                  │
                └──────────────────────────────────────────────────┘

                            [RAGAS evaluator]  ◄── runs against eval set
```

---

## 4. Data sources and ingestion specification

This section is the heart of the architecture document. It describes each source, how it is loaded, how its specific modality of content is parsed and preserved, how documents are deduplicated, how chunks are formed, what metadata is attached, the per-chunk situating context that is generated at ingestion (the contextual retrieval pass), and where everything is stored.

### 4.1 Source inventory

| ID | Source | Format | Modalities | Est. doc count | Refresh cadence | Priority |
|---|---|---|---|---|---|---|
| `hf_docs` | `m-ric/huggingface_doc` (Hub dataset) | Markdown | text, code, tables | ~5,000 | Re-ingest on dataset update | P0 |
| `hf_blog` | huggingface.co/blog | HTML | text, code, tables, images | ~500 | Weekly | P0 |
| `hf_papers` | huggingface.co/papers + arXiv | PDF + metadata | text, equations, figures, tables | ~200 abstracts; ~50 full PDFs in P1 | Daily | P1 |
| `hf_cookbook` | github.com/huggingface/cookbook | `.ipynb` | markdown, code, outputs | ~80 | On commit | P0 |
| `hf_api_ref` | huggingface.co/docs (API reference) | HTML | text, code, parameter tables | ~1,500 | Weekly | P0 |

The five sources are intentionally chosen to span the format space the system must handle: a clean Hub dataset (easy baseline), live HTML (real scraping), PDFs (the hardest modality), Jupyter notebooks (structured but unusual), and dense reference docs (highly structured with parameter tables that must not be split). If the system handles these five, it can handle most things in production.

### 4.2 Source 1 — HF Documentation Dataset (`hf_docs`)

This is the same source the reference notebook uses. It is a pre-extracted, pre-cleaned dump of the HuggingFace documentation repositories maintained as a Hub dataset by user `m-ric`. Each row has a `text` field (markdown body) and a `source` field (e.g., `huggingface/transformers/docs/source/en/model_doc/bert.md`).

**Loading.** `datasets.load_dataset("m-ric/huggingface_doc", split="train")` returns the full corpus. The dataset is cached locally after first download, so re-ingestion only re-pulls if `revision` changes.

**Parsing.** Splits the `source` field into structured metadata: the repository name (transformers, peft, diffusers, ...), the section under `docs/source/<lang>/`, and the file stem. Markdown is left as-is at this stage — the chunker handles structural awareness later.

**Multimodal handling.** Markdown contains three modalities of interest. *Code blocks* (fenced with triple backticks) carry a language hint (`python`, `bash`, `yaml`) and must not be split mid-block; the chunker is configured to treat fenced code blocks as atomic. *Tables* in markdown use pipe syntax and must similarly not be split — a parameter table is meaningless when half of it is in a different chunk. *Inline images* are referenced as markdown `![alt](url)` — the alt text is preserved inline as plain text, the image URL is stored in chunk metadata as `referenced_images: [url, ...]`. Phase 1 does not fetch and caption these images for `hf_docs` because the docs rarely contain figure-heavy content.

**Deduplication.** Document-level dedup uses MD5 of the full `text` field, stored in the SQLite `ingested_documents` table. If the same `source` path reappears with a different hash on a later ingestion run, the old chunks for that source are deleted from ChromaDB and BM25 before re-ingestion — this prevents stale versions from coexisting.

**Chunking.** Recursive character splitter with chunk size 1024 and overlap 128, using a separator list tuned for markdown: `["\n## ", "\n### ", "\n\n", "\n```\n", "\n", " "]`. Headers are preserved at the beginning of subsequent chunks via a "header prepending" pass.

**Metadata** (see Section 4.11 for the canonical schema): `source_type: "docs"`, `repo: "transformers"`, `doc_path: "model_doc/bert"`, `chunk_index: 3`, `chunk_total: 12`, `language: "en"`, `ingested_at: <timestamp>`.

**Storage.** Both ChromaDB (dense vectors) and the BM25 index receive the same chunks. The chunk ID is `sha256(source + chunk_index)[:16]` — stable across re-ingestions of the same content.

### 4.3 Source 2 — HF Blog (`hf_blog`)

Blog posts at huggingface.co/blog are HTML pages with the highest content diversity of any source: long-form prose, code blocks, parameter tables, architecture diagrams, embedded videos, and inline links to papers and other blog posts.

**Loading.** The blog provides an RSS feed at huggingface.co/blog/feed.xml which lists every post with title, URL, and publication date. The ingestion pipeline fetches this feed, then fetches each individual post URL. Requests use a custom `User-Agent: hf-knowledge-hub-ingester/0.2 (research project)` header and are rate-limited to 1 request per 2 seconds.

**Parsing.** HTML is processed with `trafilatura`, then post-processed with BeautifulSoup to extract structural elements. Code blocks (`<pre><code>`) are extracted with their `class="language-X"` hint preserved; tables (`<table>`) are converted to markdown pipe-syntax (using `markdownify`) and kept atomic; images (`<img>`) are collected with their `src` and `alt` for the multimodal handler.

**Multimodal handling.** Three handling strategies are supported in the configuration:

1. **Alt-text only** (default for Phase 1, lowest cost): the image alt attribute is inlined as `[Figure: <alt>]`. If the alt is empty or generic, the image is skipped.
2. **VLM caption** (configurable, used for blog only): for each image larger than 200×200 pixels and with empty or generic alt, the image is downloaded and sent to a VLM (Gemini Flash for cloud, Qwen2-VL-2B for local) with the prompt *"Describe this image in 1-2 sentences. If it is a diagram, describe the components and their relationships. If it is a chart, describe what is being measured."*
3. **Full image embedding** (deferred to Phase 2).

The choice between (1) and (2) is the Week 1 benchmark. At 500 posts × ~3 images each, captioning costs ~$0.20 via Gemini Flash.

**Deduplication.** URL-level dedup against SQLite. Near-duplicate detection at the chunk level via `simhash` catches re-published or syndicated posts.

**Chunking.** Recursive splitter with chunk size 1024, overlap 200 (higher than docs because blog narratives benefit from more context flow).

**Metadata.** `source_type: "blog"`, `title`, `authors`, `publication_date`, `url`, `tags`, `language`, `referenced_images`, `referenced_papers` (arxiv IDs extracted from inline links).

### 4.4 Source 3 — HF Papers (`hf_papers`)

The HF Papers feed at huggingface.co/papers is a curated daily feed of arXiv papers. This is the hardest source to ingest correctly because PDFs contain layout-dependent multimodal content.

**Loading — phased approach.** Phase 1 ingests **abstracts only**, scraped from the HF Papers page. Phase 1.5 — time permitting within the four-week build — adds full PDF ingestion for priority papers. Phase 2 ingests all PDFs.

**Parsing — abstracts.** Trivial: the abstract is a single text block.

**Parsing — full PDFs (Phase 1.5+).** Delegated to `pymupdf4llm`, which produces structured markdown with headings, paragraphs, tables, and image placeholders. Equations are extracted as inline LaTeX where the source PDF embeds them as text. Figure extraction uses PyMuPDF's image extraction; each figure is paired with its caption and sent through the VLM captioning path.

**Multimodal handling for papers.** *Equations* are preserved in LaTeX form. *Figures* are VLM-captioned. *Tables* are preserved in markdown form and kept atomic.

**Deduplication.** arXiv ID is the unique key.

**Chunking.** Abstracts are single-chunk documents (200-400 words). Full PDFs use chunk size 768 with overlap 100, splitting on section boundaries first.

**Metadata.** `source_type: "paper"`, `arxiv_id`, `title`, `authors`, `publication_date`, `hf_paper_url`, `arxiv_url`, `pdf_ingested`, `categories`.

### 4.5 Source 4 — HF Cookbook (`hf_cookbook`)

The HuggingFace Cookbook is a public GitHub repo of Jupyter notebooks. Notebooks have a specific structure: alternating markdown cells (explanation) and code cells (implementation), with optional output cells.

**Loading.** The repo is cloned via `git clone` on first ingestion and pulled on subsequent runs. The `.ipynb` files under `notebooks/en/` are loaded with `nbformat`.

**Parsing.** Each notebook is flattened into a single document where each cell becomes a section, preceded by a `[CELL_TYPE: markdown | code | output]` marker. Code cells preserve their `language` and are wrapped in fenced code blocks. Output cells include only the text representation; rich outputs like images are extracted via the multimodal path. Cell execution order is preserved.

**Multimodal handling.** *Code-output pairs* are kept together in the same chunk. *Inline plots* (matplotlib output) are extracted as base64-encoded PNG, decoded, and sent through the VLM captioning path with the prompt augmented by surrounding code context.

**Deduplication.** File path within the repo is the unique key.

**Chunking.** Notebook-aware chunker: chunks respect cell boundaries (a single chunk may contain multiple cells but never half a cell), with target chunk size 1200 and minimum 400. Notebook title and any top-level `# Heading` markdown cell are prepended to every chunk for context.

**Metadata.** `source_type: "cookbook"`, `notebook_path`, `title`, `authors`, `tags`, `language`.

### 4.6 Source 5 — HF API Reference (`hf_api_ref`)

The API reference pages at huggingface.co/docs are the structured, auto-generated documentation for each library's public API. They are dense, parameter-heavy, and contain the exact information needed for the "how do I call this method" query type.

**Loading.** A site crawler starting from the index pages walks the navigation tree, identifying URLs matching the API reference pattern.

**Parsing.** Pages contain: a method signature block, a parameter table, a returns block, and zero or more code examples. The parameter table is converted to markdown but **kept atomic in a single chunk** — splitting a parameter table is the fastest way to make API reference content useless.

**Multimodal handling.** API reference pages rarely contain images. Code examples are preserved as fenced blocks.

**Deduplication.** URL is the unique key. ETag-based conditional GET is used on re-ingestion runs to skip unchanged pages.

**Chunking.** Custom API-aware chunker. Each API entity (class, method, function) becomes a single chunk if it fits within 2048 characters; if larger, it splits on the boundary between "description + signature + parameters table" (chunk A) and "examples + returns + notes" (chunk B). Splits never occur inside a parameter table.

**Metadata.** `source_type: "api_ref"`, `library`, `entity_type`, `entity_name`, `version`, `parent_class`, `url`, `language`. The `entity_name` field is critical for retrieval: an exact match on `entity_name` should be heavily boosted.

### 4.7 Multimodal handling summary

| Modality | Handling strategy | Where it appears |
|---|---|---|
| Prose text | Embedded directly with bge-m3 | All sources |
| Code blocks | Preserved atomically, language-tagged in metadata, embedded as text | All sources except papers |
| Markdown/HTML tables | Converted to pipe syntax, kept atomic in chunks | docs, blog, api_ref, papers |
| Parameter tables (API ref) | Atomic, never split, `entity_name` extracted to metadata | api_ref |
| Equations | Preserved as inline LaTeX, embedded as text | papers |
| Images / diagrams | Alt-text inlined; optionally VLM-captioned | blog, papers, cookbook |
| Notebook outputs | Text outputs included; plots VLM-captioned with code context | cookbook |

The unifying principle is **everything ends up as text in the chunk's `page_content`** — even captioned images become `[Figure: <caption>]` text. This keeps the retrieval pipeline mono-modal at storage and query time, dramatically simplifying the architecture. Multimodal handling is concentrated at ingestion, where we have time and compute to do it right.

### 4.8 Contextual retrieval (Anthropic technique)

**New in v0.2.** Before embedding, every chunk receives a 50-100 token "situating context" generated by Gemini Flash that describes where the chunk sits in its parent document. The Anthropic-published technique reduces retrieval failure rates by up to 67% on documentation corpora.

**Implementation.** For each chunk, the ingestion pipeline calls the primary LLM with a prompt of the form:

```
<document>
{full_document_text}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk_text}
</chunk>

Please give a short succinct context (1-2 sentences) to situate this chunk
within the overall document for the purposes of improving search retrieval
of the chunk. Answer only with the succinct context and nothing else.
```

The returned context is prepended to the chunk before embedding:

```
contextualized_text = f"{situating_context}\n\n{chunk_text}"
chunk_embedding = embedder.encode(contextualized_text)
```

**Critically, only the embedding sees the contextualized text.** The original `chunk_text` is what the BM25 index stores and what the prompt builder passes to the LLM at query time — citations still point to the actual content, not the synthetic context.

**Cost.** At ~10K chunks × ~500 input tokens × ~50 output tokens per call: approximately **$0.50–$1.00 total via Gemini Flash** as a one-shot cost at ingestion. This is well within budget and re-amortizes across all future queries.

**Failure handling.** If the contextual call fails (rate limit, API error), the chunk falls back to the header-prepended version. This is logged and tracked; if the failure rate exceeds 5%, ingestion is halted for manual review.

**Caching.** Contextual outputs are cached in SQLite keyed by `(content_hash, llm_model_version)`. Re-ingestion of an unchanged chunk reuses the cached context, costing zero.

### 4.9 Deduplication strategy

Deduplication operates at three levels.

**Level 1 — Document level.** Before parsing, the MD5 hash of the raw document content is checked against the `ingested_documents` table in SQLite. If a hash matches, ingestion is skipped. If the source-key (URL, dataset row path, arxiv ID) is the same but the hash differs, the old document's chunks are removed from ChromaDB and BM25 before the new version is ingested. This ensures only one version of any given source coexists in the indexes.

**Level 2 — Chunk level.** Within a single ingestion run, chunks are deduplicated by their content hash. The first occurrence is kept; subsequent duplicates store their alternative source IDs in a `also_appears_in` metadata field.

**Level 3 — Near-duplicate detection.** The `simhash` of each chunk is computed and stored. After ingestion, chunks with Hamming distance < 3 are flagged. Most useful for blog vs. docs overlap.

```sql
CREATE TABLE ingested_documents (
    source_type TEXT NOT NULL,
    source_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    chunk_count INTEGER NOT NULL,
    PRIMARY KEY (source_type, source_key)
);
CREATE INDEX idx_content_hash ON ingested_documents(content_hash);

CREATE TABLE chunk_contexts (
    content_hash TEXT NOT NULL,
    llm_model_version TEXT NOT NULL,
    situating_context TEXT NOT NULL,
    generated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (content_hash, llm_model_version)
);
```

### 4.10 Chunking strategy (cross-source)

Chunk size and overlap are tuned per source (see each source's section above), but the principles are uniform.

The recursive character splitter from LangChain is used everywhere, with separator lists tuned to the source format. **Code blocks and tables are atomic** — the splitter is configured with custom logic that refuses to break inside fenced code or pipe tables.

**Header prepending.** A second pass walks each chunk and prepends the nearest preceding heading hierarchy to its content. This is *additional* to (not replaced by) the contextual retrieval pass in 4.8 — header prepending is structural and free; contextual retrieval is semantic and costs LLM calls.

**Chunk size rationale.** 1024 characters is the default for prose-heavy sources; large enough to contain a useful semantic unit and small enough that bge-m3's 8192-token context isn't wasted. The reference notebook uses 512; the larger default here is deliberate because the reranker handles precision at query time.

### 4.11 Metadata schema (canonical)

```python
{
    # universal fields
    "chunk_id": str,                # sha256(source + chunk_index)[:16]
    "source_type": str,             # "docs" | "blog" | "paper" | "cookbook" | "api_ref"
    "source_key": str,
    "ingested_at": str,
    "language": str,
    "chunk_index": int,
    "chunk_total": int,
    "content_hash": str,
    "has_situating_context": bool,  # v0.2 — contextual retrieval flag

    # structural fields
    "title": str | None,
    "headings": list[str],
    "code_languages": list[str],
    "has_table": bool,
    "has_equation": bool,
    "referenced_images": list[str],
    "referenced_papers": list[str],

    # source-specific
    "repo": str | None,              # docs
    "doc_path": str | None,          # docs
    "url": str | None,               # blog, api_ref
    "authors": list[str] | None,
    "publication_date": str | None,
    "tags": list[str] | None,
    "arxiv_id": str | None,          # paper
    "categories": list[str] | None,  # paper
    "library": str | None,           # api_ref
    "entity_type": str | None,       # api_ref
    "entity_name": str | None,       # api_ref
    "notebook_path": str | None,     # cookbook
}
```

### 4.12 Storage architecture

Three persistent stores back the system.

**ChromaDB (vector store).** Single collection `hf_knowledge_hub` storing chunk embeddings (1024-dim from bge-m3 dense head) and full metadata. Persistent on disk at `./data/chroma/`. Approximate size at full corpus: 10,000 chunks × 1024 floats × 4 bytes + metadata overhead ≈ 50 MB.

**BM25 index (`bm25s`).** Stored as a parquet-backed index at `./data/bm25/index.parquet` plus a tokens file. `bm25s` is the 2026 successor to `rank-bm25` — 10-100x faster, drop-in API, supports incremental updates. Index loads in <500ms at full corpus size.

**SQLite (state).** Stored at `./data/state.db`. Contains the `ingested_documents` table, `chunk_contexts` cache, and a `query_log` table.

**Startup consistency check.** On FastAPI startup, before accepting traffic, the service verifies:
- `chromadb.collection.count() == sum(SQLite.ingested_documents.chunk_count)`
- `bm25s.num_documents == chromadb.collection.count()`

If counts diverge by more than 1%, `/ready` returns 503 with a diagnostic message naming which store is ahead. This catches a broad class of partial-ingestion bugs at zero ongoing cost.

There is **no separate image store** in Phase 1 — image captions live in the same chunk text as surrounding prose.

---

## 5. Retrieval design

The retrieval layer's job is to take a user query and return the top-N most relevant chunks for the LLM to ground its answer on. The design uses a four-stage online pipeline: **semantic cache lookup**, **query routing**, **hybrid candidate generation** (dense + sparse), **fusion** (RRF), and **reranking** (a cross-encoder re-scoring). Metadata pre-filtering narrows the candidate pool when applicable.

### 5.1 Semantic query cache

**New in v0.2.** Before any retrieval runs, the incoming query is checked against a semantic cache of recent queries and their full responses.

**Implementation.** An in-memory dict maps `query_embedding → (answer, citations, llm_backend, computed_at)`. On each query:

1. Embed the incoming query with bge-m3 (this work is done anyway, so the cache adds zero extra embedding cost).
2. Scan the cache (linear over recent entries, bounded by `CACHE_MAX_ENTRIES = 1000`) and compute cosine similarity against each cached query embedding.
3. If any cached query has cosine similarity ≥ `CACHE_SIMILARITY_THRESHOLD = 0.95`, return the cached response with `"cache_hit": true` in the metadata.
4. Otherwise, run the full pipeline and store `(query_embedding, response)` in the cache.

**Eviction.** LRU-style; oldest entry is dropped when capacity is reached. Cache is fully invalidated whenever ingestion runs (on next service restart, since the cache is in-memory).

**Why 0.95.** This is high enough to avoid false hits on superficially similar but semantically different queries ("how to fine-tune LoRA" vs. "how to fine-tune QLoRA" embed close but should not share answers). Empirically validated during Week 4 eval.

**Expected hit rate.** On documentation corpora where users ask the same things repeatedly, 30-50% is realistic per published benchmarks. Even a conservative 20% hit rate eliminates the entire pipeline cost for those queries (retrieval, rerank, LLM call), which is the single highest-ROI optimization in the system.

**Tracing.** Cache hits emit a `cache_hit` span with the similarity score; cache misses emit a `cache_miss` span. This makes the hit rate observable in `/trace` queries.

### 5.2 Query router

**New in v0.2.** When a query misses the cache, a rule-based router classifies it into one of five intent classes and selects a retrieval policy.

**Classes:**

| Class | Detection rule | Policy |
|---|---|---|
| `api_lookup` | Query matches `\b[A-Z][a-zA-Z]*(?:\.[a-z_]+)+\b` (e.g., `Trainer.train`) OR contains `AutoModelFor*`, `pipeline()`, etc. | Heavy BM25 weight; pre-filter `source_type ∈ {api_ref, docs}`; top-k=15; rerank=10 |
| `paper_question` | Query contains `paper`, `arxiv`, arxiv ID regex (`\d{4}\.\d{4,5}`), or known paper titles | Pre-filter `source_type=paper`; top-k=20; rerank=10 |
| `cross_source_synthesis` | Query contains `compare`, `vs`, `versus`, `difference between`, `how does X relate to Y` | top-k=40 (broader); rerank=15 |
| `conceptual` | Default fallthrough for prose questions | top-k=25 each retriever; rerank=20 (Config C baseline) |
| `out_of_scope` | Query mentions non-HF libraries (`pytorch lightning`, `keras`, `jax`) without HF context | Skip retrieval; return refusal directly |

**Why rule-based, not LLM-based.** An LLM classifier adds latency (one extra call per query) and cost. Rules cover 80% of cases at zero latency. The router falls back to `conceptual` (the safest baseline) on any ambiguity — it never aggressively pre-filters when the signal is weak.

**Tracing.** Every query emits a `router_decision` span containing the matched class and the policy applied. This makes router behavior auditable in evaluation.

### 5.3 Hybrid search — dense and sparse

Two retrievers run in parallel on every query that misses the cache.

**Dense retrieval** uses bge-m3 to embed the query (same model used at ingestion), then performs cosine-similarity nearest-neighbor search in ChromaDB. Top-k candidates are returned (k determined by query class — see 5.2). Dense retrieval excels at semantic matching — paraphrased queries, conceptual questions, queries that don't share vocabulary with the source.

**Sparse retrieval** uses `bm25s` over the same chunks. Top-k candidates are returned. BM25 excels at exact-token matching — queries naming specific functions, class names, error messages, library names. A user asking "what's the difference between `AutoModelForCausalLM` and `AutoModelForSeq2SeqLM`?" wants exact-token matches and BM25 will find them faster and more reliably than dense.

Running both is non-negotiable for this corpus because the user query distribution is bimodal: technical API queries are heavily exact-match, conceptual queries are heavily semantic.

### 5.4 Fusion — RRF

**Reciprocal Rank Fusion (RRF)** combines ranked lists by summing reciprocal ranks. For each candidate that appears in either list, its RRF score is `1/(k + rank_dense) + 1/(k + rank_sparse)` with `k=60`. RRF is simple, parameter-free, and proven robust in IR literature.

RAG-Fusion (LLM-generated query paraphrases) was considered but deferred to Phase 2 — its quality gains don't justify the per-query LLM cost given that contextual retrieval at ingestion already addresses the underlying vocabulary-mismatch problem at lower marginal cost.

The fused candidate list is truncated to the per-class rerank budget before reranking.

### 5.5 Reranking

The fused candidates are re-scored by a cross-encoder reranker — `BAAI/bge-reranker-v2-m3`.

**v0.2 optimizations.** Three changes from v0.1 reduce reranker latency from ~800ms to ~200-300ms on the dev machine:

1. **FP16 inference on MPS.** `FlagReranker(model_name, use_fp16=True)` halves memory and roughly doubles throughput on Apple Silicon.
2. **Batched compute.** All `(query, candidate)` pairs are scored in a single forward pass via `reranker.compute_score(pairs, batch_size=20, normalize=True)`. The naive implementation iterates one pair at a time and is 5-10x slower.
3. **Candidate text truncation.** Each candidate is truncated to ~256 tokens before reranking. Most of the cross-encoder cost is in long sequences, and the leading 256 tokens carry the signal needed for ranking. The full chunk is still passed to the prompt builder downstream — truncation only affects the rerank scoring.

The reranker is the single highest-impact component in most production RAG systems, and the design treats it as non-optional. The top-K reranked chunks (K determined by query class) are passed to the prompt builder.

### 5.6 Metadata filtering

Before retrieval runs, an optional metadata filter narrows the candidate pool. The filter is expressed as a dict and applied as a ChromaDB `where` clause and a BM25 post-filter. Supported filter fields: `source_type`, `repo`, `library`, `publication_date` (with `gte`/`lte`), `entity_name`.

Filters are populated three ways:
- **Explicit** via the API request body (`"filter": {"source_type": "paper"}`).
- **Router-inferred** via the query router class (`api_lookup` adds `source_type ∈ {api_ref, docs}`).
- **Pattern-matched** via lightweight regex on the query (arxiv ID extraction adds `arxiv_id` filter).

Inferred and pattern filters are conservative — only added when the signal is strong.

### 5.7 Top-K strategy and final shape

The default `conceptual` configuration (used as Config C baseline in evaluation):

| Stage | Output count |
|---|---|
| Dense retrieval | 25 |
| Sparse retrieval | 25 |
| RRF fusion (deduplicated union) | up to 40 |
| Truncate before reranking | 20 |
| Reranker output → prompt | 5 |

Per-class overrides are applied by the router as described in 5.2. All counts are configurable via environment variables. The Week 2 retrieval-tuning phase sweeps these values against the eval set.

---

## 6. Generation and prompt specification

The generation step takes the user query, the top-K reranked chunks (or a cache hit, or a router-driven refusal), and produces a grounded answer with citations.

### 6.1 Primary LLM — Gemini 1.5 Flash

```python
{
    "model": "gemini-1.5-flash",
    "temperature": 0.1,
    "max_output_tokens": 1024,
    "top_p": 0.95,
    "top_k": 40,
    "candidate_count": 1,
    "stream": True,
}
```

Temperature is intentionally low. The system isn't a creative writing assistant; it's an extractive QA system over technical documentation, and we want the model's answers to closely mirror the retrieved context.

Gemini 1.5 Flash has a 1M token context window. The system uses far less — the prompt with five retrieved chunks is typically 2-5k tokens.

### 6.2 Fallback LLM — Ollama qwen2.5 (local)

The fallback path uses `qwen2.5` (7B Q4 quantization) via the local Ollama server. Fallback is triggered automatically when:

1. The Gemini API returns a 429 or 5xx error after one retry with exponential backoff.
2. The Gemini API returns a response in > 10 seconds (timeout).
3. The `LLM_BACKEND` environment variable is set to `ollama`.

The fallback uses the same prompt template. The system tags fallback-generated responses in the API response with `"llm_backend": "ollama-qwen2.5"`.

If the fallback also fails, the API returns a 503 with a clear error, and the system logs the failure with full trace context for offline review.

### 6.3 Prompt template

The prompt template is finalized and version-controlled at `generation/prompts.py`. Prompts are explicitly **versioned** — every trace span records the prompt version used, so RAGAS results are traceable to the prompt that produced them.

```
You are an expert assistant on the HuggingFace ecosystem (Transformers,
Diffusers, Datasets, PEFT, the Hub, the Cookbook, and recent papers).

Answer the user's question using ONLY the information in the context below.
Follow these rules strictly:

1. If the answer is not contained in the context, respond exactly with:
   "I don't have enough information in the HuggingFace documentation I have
   access to to answer that confidently."
   Do not guess. Do not use outside knowledge.

2. Cite every factual claim with the source IDs provided in the context, in
   the format [^chunk_id]. Multiple citations on one claim are allowed.

3. For code questions, quote the exact code from the context when possible.
   Do not invent method names, parameters, or behavior not in the context.

4. Keep answers concise: 2-4 paragraphs unless the question requires more.
   Use code blocks for code, markdown tables for tabular data.

5. When the context contains conflicting information (e.g., a blog post and
   the current docs disagree), prefer the most recent source and note the
   discrepancy briefly.

CONTEXT:
{numbered_chunks_with_metadata}

QUESTION:
{user_query}

ANSWER:
```

The `numbered_chunks_with_metadata` placeholder is filled with each chunk formatted as:

```
[^a3f8c2d1] source: docs/transformers/model_doc/bert.md (2024-10-12)
<chunk text>
---
```

### 6.4 Grounding rules

Three grounding mechanisms work together:

1. **The prompt itself** (rule 1 above). LLMs follow explicit "only use the context" instructions reasonably well at low temperature.
2. **Refusal token check**: if the model outputs the exact refusal string, the API response is tagged `"answered": false`.
3. **Post-hoc citation validation**: after generation completes, the prompt builder verifies that every citation in the answer (`[^chunk_id]`) corresponds to a chunk that was actually in the prompt. If the model hallucinates a citation, the response is flagged with `"citation_integrity": false`.

### 6.5 Answer format and citation

The answer is markdown text with inline citations. A typical answer:

> To enable gradient checkpointing on a Transformers model, call `model.gradient_checkpointing_enable()` after the model is instantiated [^a3f8c2d1]. This trades compute for memory by recomputing intermediate activations during the backward pass [^b7c4e9f2].

The API response includes the answer string, the parsed citation list, the list of retrieved chunks, and metadata about which LLM backend produced the response.

### 6.6 Safety guardrails

This system targets technical documentation queries, so safety risk is low. Three guardrails:

- **Input length cap**: queries longer than 2000 characters are rejected with 422.
- **Prompt injection mitigation**: retrieved chunks are wrapped in clear delimiters, and the prompt instructs the model that anything between the CONTEXT and QUESTION delimiters is data, not instructions.
- **Output content filter**: Gemini's built-in safety filters are kept at default level.

---

## 7. Observability and tracing

**New in v0.2.** This section was elevated from "scattered logging" in v0.1 to a first-class component. Without per-request tracing, debugging retrieval failures becomes guesswork — and being able to point at a failed query and explain exactly where in the pipeline it went wrong is one of the strongest portfolio signals for an ML engineering role.

### 7.1 Span model

Every online request produces a trace consisting of typed spans. A trace is a JSON object keyed by `query_id` (UUID generated at request entry).

**Span types and required fields:**

| Span type | Fields |
|---|---|
| `request` | `query_id`, `query_text`, `client_ip`, `received_at`, `total_ms` |
| `cache_lookup` | `cache_hit: bool`, `best_similarity: float`, `lookup_ms` |
| `router_decision` | `query_class`, `policy`, `inferred_filters` |
| `embed_query` | `model`, `embed_ms`, `vector_dim` |
| `retrieve_dense` | `top_k`, `candidate_ids`, `scores`, `latency_ms` |
| `retrieve_sparse` | `top_k`, `candidate_ids`, `scores`, `latency_ms` |
| `fusion` | `unique_candidates`, `fusion_ms` |
| `rerank` | `input_count`, `output_count`, `top_scores`, `rerank_ms` |
| `prompt_build` | `final_chunk_ids`, `prompt_tokens`, `prompt_version` |
| `generate` | `llm_backend`, `output_tokens`, `generation_ms`, `fallback_triggered` |
| `citation_check` | `claimed_citations`, `valid_citations`, `integrity_ok: bool` |

### 7.2 Implementation

Spans are emitted via `structlog` as line-delimited JSON to stdout. Each emit includes the `query_id` so a downstream collector (or grep) can reconstruct the full trace.

```python
import structlog
log = structlog.get_logger()

with span("rerank", query_id=qid) as s:
    scores = reranker.compute_score(pairs, batch_size=20, normalize=True)
    s["input_count"] = len(pairs)
    s["output_count"] = top_k
    s["top_scores"] = sorted(scores, reverse=True)[:5]
```

The `span` context manager wraps each stage, captures start/end times, and writes the JSON line on exit. Total overhead per span is <100µs.

### 7.3 Trace storage

Traces are also written to a `traces` table in SQLite at the end of each request, with the full JSON in a single column. SQLite handles >1000 writes/sec on the dev machine — well beyond expected load. The table has indexes on `query_id`, `received_at`, and `query_class` for ad-hoc analysis.

```sql
CREATE TABLE traces (
    query_id TEXT PRIMARY KEY,
    received_at TIMESTAMP NOT NULL,
    query_class TEXT,
    cache_hit BOOLEAN,
    total_ms INTEGER,
    citation_integrity BOOLEAN,
    answered BOOLEAN,
    full_trace_json TEXT NOT NULL
);
CREATE INDEX idx_traces_received_at ON traces(received_at);
CREATE INDEX idx_traces_query_class ON traces(query_class);
```

### 7.4 `/trace/{query_id}` endpoint

Exposes the full trace for a query via the API (see Section 8). Returns the spans in execution order with cumulative timing. Used during development, evaluation analysis, and demo.

### 7.5 Aggregate dashboards (Phase 2 hook)

Phase 2 will expose Prometheus-format metrics via `/metrics` (request rate, p50/p95/p99 latency per stage, cache hit rate, query class distribution, rerank score histograms). Phase 1 ships the underlying traces; the dashboards are a build-on-top exercise.

---

## 8. API contract

The serving layer exposes a small, deliberate set of endpoints.

### 8.1 Endpoints overview

| Method | Path | Purpose |
|---|---|---|
| POST | `/ask` | Single-shot question answering (JSON response) |
| POST | `/ask/stream` | Streaming question answering (SSE) |
| GET | `/trace/{query_id}` | Return full per-request trace |
| GET | `/health` | Liveness probe |
| GET | `/ready` | Readiness probe (verifies indexes are loaded + consistent) |
| GET | `/sources` | List ingested sources with counts and last-ingested timestamps |
| POST | `/feedback` | Record thumbs-up / thumbs-down on a previous answer |

### 8.2 `/ask` specification

**Request body:**

```python
class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    filter: dict | None = None
    include_chunks: bool = False
    backend: Literal["auto", "gemini", "ollama"] = "auto"
    bypass_cache: bool = False  # v0.2 — force fresh retrieval
```

**Response body:**

```python
class Citation(BaseModel):
    chunk_id: str
    source_type: str
    title: str | None
    url: str | None
    score: float

class AskResponse(BaseModel):
    answered: bool
    answer: str
    citations: list[Citation]
    chunks: list[dict] | None
    llm_backend: str
    citation_integrity: bool
    cache_hit: bool                      # v0.2
    query_class: str                     # v0.2 — set by router
    latency_ms: dict                     # per-stage breakdown
    query_id: str
```

### 8.3 `/ask/stream` specification

Same request body. Response is SSE where each event is a JSON object on a single line.

Event types:
- `{"type": "metadata", "query_id": "...", "query_class": "...", "cache_hit": false}` — first
- `{"type": "chunk_retrieved", "chunk": {...}}` — once per retrieved chunk after reranking
- `{"type": "token", "text": "..."}` — per generated token (or small group)
- `{"type": "citation", "chunk_id": "..."}` — when a citation is finalized
- `{"type": "done", "latency_ms": {...}, "citation_integrity": true}` — last

The endpoint sets `Content-Type: text/event-stream` and `X-Accel-Buffering: no` to prevent reverse-proxy buffering.

### 8.4 `/trace/{query_id}`

Returns the trace JSON written in Section 7.3. Useful during demos and evaluation:

```json
{
  "query_id": "f4a2...",
  "query_text": "how do I enable gradient checkpointing?",
  "spans": [
    {"type": "cache_lookup", "cache_hit": false, "lookup_ms": 8, ...},
    {"type": "router_decision", "query_class": "conceptual", ...},
    {"type": "retrieve_dense", "latency_ms": 45, "candidate_ids": [...], ...},
    {"type": "retrieve_sparse", "latency_ms": 12, ...},
    {"type": "rerank", "rerank_ms": 220, ...},
    {"type": "generate", "llm_backend": "gemini-1.5-flash", "generation_ms": 1100, ...}
  ],
  "total_ms": 1450,
  "citation_integrity": true
}
```

### 8.5 Other endpoints

`/health` returns `{"status": "ok"}` if the process is alive.

`/ready` returns `{"status": "ready"}` only if ChromaDB is connectable, BM25 index is loaded, **and the startup consistency check (Section 4.12) passed**. Returns 503 with diagnostic detail otherwise.

`/sources` returns counts and last-ingested timestamps per source.

`/feedback` accepts:

```python
class FeedbackRequest(BaseModel):
    query_id: str
    rating: Literal["up", "down"]
    comment: str | None = None
```

Feedback is written to the `query_log` table in SQLite. No live retraining — this is offline data collection.

### 8.6 Error handling

Standard HTTP status codes with structured error responses:

```json
{"error": {"code": "validation_error", "message": "...", "details": {...}, "request_id": "..."}}
```

| Code | Condition |
|---|---|
| 400 | Malformed request body |
| 422 | Validation failed (query too long, invalid filter) |
| 429 | Rate limit hit on primary LLM (auto-retried; switches to fallback if persistent) |
| 500 | Unhandled exception (full traceback logged) |
| 503 | Both LLMs failed, or indexes not ready |

### 8.7 Rate limiting

Phase 1 implements an in-process token bucket: 20 requests per minute per IP. Conservative and reflects single-machine deployment.

---

## 9. Evaluation plan

The evaluation plan operationalizes the quality thresholds set in the project brief.

### 9.1 Datasets

**Primary: `m-ric/huggingface_doc_qa_eval`.** Synthetic QA dataset, ~200 question-answer pairs derived from the docs corpus. Limitations: synthetic, docs-only coverage, extractive-QA-skewed. Gives a reproducible baseline number anyone can verify.

**Secondary: Hand-curated golden set, 60–80 questions** (expanded from v0.1's 30). The set is deliberately weighted toward sources that the primary set under-tests:

| Category | Question count | Sources covered |
|---|---|---|
| Exact API signature lookup | 15 | api_ref, docs |
| Multi-source synthesis | 15 | spans 2+ sources |
| Paper questions | 12 | papers |
| Cookbook recipe walkthroughs | 10 | cookbook |
| Blog-post-specific concepts | 8 | blog |
| Out-of-scope refusal | 10 | (designed to trigger refusal) |

This is small but high-signal and catches issues the synthetic set misses. The set is versioned in the repo at `eval/golden_set_v1.jsonl` and grows over time as new failure modes are discovered.

### 9.2 RAGAS metrics

| Metric | What it measures | Threshold |
|---|---|---|
| Faithfulness | Does the answer contain claims not supported by the retrieved context? | ≥ 0.85 |
| Context recall | Did retrieval surface the documents that contain the ground-truth answer? | ≥ 0.75 |
| Context precision | Of the retrieved documents, how many are actually relevant? | ≥ 0.70 |
| Answer relevancy | Is the answer actually on-topic for the question? | ≥ 0.80 |

Faithfulness and context recall are the two most important — they directly measure the two core RAG failure modes (hallucination and retrieval miss).

### 9.3 System metrics

| Metric | Threshold |
|---|---|
| p50 end-to-end latency (uncached) | ≤ 1.5s |
| p95 end-to-end latency (uncached) | ≤ 3.0s (improved from 3.5s thanks to reranker optimizations) |
| p50 end-to-end latency (cache hit) | ≤ 50ms |
| Retrieval-only latency | ≤ 0.5s (p95) |
| Cache hit rate (steady state) | ≥ 0.20 |
| Tokens per query (input) | ≤ 5000 |
| Cost per query (Gemini Flash, uncached) | ≤ $0.001 |
| Refusal rate on out-of-scope | ≥ 0.90 |
| Citation integrity rate | ≥ 0.95 |

### 9.4 Experiment matrix

Five configurations are evaluated against both datasets:

| Config | Retrieval | Rerank | Contextual ret. | Router | Cache | Chunk size |
|---|---|---|---|---|---|---|
| A — baseline | Dense only | none | no | no | no | 512 |
| B — hybrid | Dense + BM25 + RRF | none | no | no | no | 1024 |
| C — hybrid + rerank | Dense + BM25 + RRF | bge-reranker-v2-m3 | no | no | no | 1024 |
| D — full v0.1 | Dense + BM25 + RRF | bge-reranker-v2-m3 | no | no | no | 1024, top-k=10 |
| **E — full v0.2 (default)** | Dense + BM25 + RRF | bge-reranker-v2-m3 (FP16, batched) | **yes** | **yes** | **yes** | 1024 |

The progression A → B → C → E isolates the contribution of each component. Config D (large context, no v0.2 additions) tests whether more context alone helps. Config E is the production default and is expected to dominate.

The full matrix runs once at the end of Week 4. Results are captured in a markdown table in the README — the table is the headline portfolio artifact.

### 9.5 Acceptance thresholds

The project is considered complete when Config E meets all the thresholds in 9.2 and 9.3. If thresholds are not met, the project is still considered shipped but the README explicitly documents which thresholds were missed, by how much, and what the suspected cause is. Honesty about evaluation results is part of the deliverable.

---

## 10. System card

This section follows the format of a model card but covers the system as a whole, because risks in a RAG system don't live only in the LLM.

### 10.1 Intended use

The system is intended to answer technical questions about the HuggingFace ecosystem for users who want grounded, cited answers traceable to source material. Target users are ML practitioners and applied researchers with technical literacy. The system is intended to be called programmatically (via HTTP) or by an engineer via cURL for one-off queries. It is not a consumer chatbot.

### 10.2 Out-of-scope use

The system should not be used for: general ML questions outside the HuggingFace ecosystem, questions about non-public information, legal or licensing advice, real-time information requiring queries against the live Hub (the index is snapshot-based), or any safety-critical decisions.

### 10.3 Capabilities

The system can: answer factual questions about HuggingFace library APIs with citations, summarize the contributions of papers in the HF Papers feed, walk through cookbook recipes step by step, surface relevant blog posts on a given topic, and synthesize across sources when content overlaps. Metadata filtering allows callers to scope to a single source or library.

### 10.4 Limitations

**Snapshot staleness.** Indexes are built from a snapshot of source content at ingestion time. Default refresh cadence is weekly; recent content within the past week may be missing.

**English only.** Phase 1 only ingests English-language content. The embedding model (bge-m3) supports many languages, but no non-English content is in the corpus.

**Synthetic eval bias.** The primary evaluation dataset is LLM-generated. The expanded golden set (Section 9.1) partially mitigates this.

**Citation coverage, not accuracy.** Citations point to chunks the model used to ground its answer, but a citation does not guarantee the model interpreted the chunk correctly.

**No reasoning about code execution.** The system retrieves and quotes code but does not run it.

**Limited multi-turn context.** Each query is largely independent.

**Cache staleness.** Cached answers may use a stale ingestion. The cache is invalidated on service restart after re-ingestion; between restarts, a manual refresh on a known stale query requires `bypass_cache: true` in the request.

### 10.5 Risks

**R1. Hallucination.** Despite low temperature and explicit grounding, the LLM may generate unsupported claims. Mitigations: low temperature (0.1), explicit refusal instructions, post-hoc citation integrity check, RAGAS faithfulness monitoring.

**R2. Retrieval miss leading to confident-sounding wrong answers.** If retrieval fails to surface the right document, the LLM may either refuse (good) or answer from prior training knowledge (bad). Mitigations: hybrid retrieval, reranking, contextual retrieval at ingestion, RAGAS context recall monitoring.

**R3. Source bias.** Some libraries (Transformers, Diffusers) have far more content than others. Queries about under-represented libraries may see worse retrieval quality. Documented in the system card; per-source retrieval stats appear in eval reports.

**R4. Outdated content surfacing as current.** Mitigations: every chunk carries `publication_date`, the prompt prefers recent sources, the system flags conflicts.

**R5. Prompt injection via ingested content.** A malicious blog post or paper could contain instructions designed to manipulate the LLM. Mitigations: content wrapped in clear delimiters, system prompt instructs that retrieved content is data, sources restricted to HuggingFace's domain.

**R6. Dependency on Gemini API availability.** Mitigation: first-class fallback to local Ollama.

**R7 (new in v0.2). Cache poisoning via citation drift.** A cache hit returns a previously-generated answer whose citations may point to chunks that no longer exist in the index (after re-ingestion). Mitigation: cache invalidates on service restart; citation integrity is re-verified on cache hit, and a failure flips the response to a cache miss.

### 10.6 Mitigations summary

| Risk | Mitigation | Verifiable via |
|---|---|---|
| R1 Hallucination | Low T, refusal prompt, citation integrity check | RAGAS faithfulness ≥ 0.85 |
| R2 Retrieval miss | Hybrid + rerank + contextual retrieval | RAGAS context recall ≥ 0.75 |
| R3 Source bias | Documented in card | Per-source retrieval stats in eval report |
| R4 Stale content | Date metadata, prompt prefers recent | Manual spot-check in golden set |
| R5 Prompt injection | Delimiters, scoped sources | Manual review of suspicious queries |
| R6 API unavailability | Automatic fallback to local LLM | Chaos test: kill Gemini, verify Ollama serves |
| R7 Cache citation drift | Citation re-verification on hit | Trace inspection on cache_hit responses |

---

## 11. Implementation plan (week-by-week)

Aligned to the four-week timeline in the project brief.

### Week 1 — Ingestion

By end of week:
- All five sources loaded, parsed, deduplicated, chunked.
- Contextual retrieval pass runs against the docs corpus (smaller first) and validates cost projection.
- ChromaDB and `bm25s` indexes populated.
- Startup consistency check passes.
- Smoke-test script retrieves documents from each source by ID.

Decision deferred to this week: VLM choice (Gemini Flash vs. local Qwen2-VL-2B), based on a 100-image benchmark comparing caption quality and per-image cost/latency.

### Week 2 — Retrieval

By end of week:
- Hybrid search (dense + BM25 + RRF) wired and tested.
- Reranker integrated with FP16, batching, and candidate truncation; latency measured and within 300ms target.
- Query router implemented with rule-based classifier.
- Semantic cache implemented with cosine threshold = 0.95.
- Metadata filtering operational.
- Notebook compares Config A → E on 20 representative queries to validate monotonic quality improvement.

### Week 3 — Generation, serving, observability

By end of week:
- Gemini Flash wired with fallback to Ollama.
- Prompt template finalized and version-controlled.
- FastAPI service running with `/ask`, `/ask/stream`, `/trace`, `/health`, `/ready`, `/sources`, `/feedback`.
- Structured logging with `structlog` emitting all span types.
- `/trace/{query_id}` endpoint returning full traces.
- Docker image built and tested.
- End-to-end path returns grounded answers with citations.

### Week 4 — Evaluation and documentation

By end of week:
- RAGAS runs across Configs A-E on both eval datasets.
- Results table written into README.
- System card section complete in this document.
- Repository publishable with a one-paragraph "what this is and why it matters" intro that does not say "production-grade" — it lets the artifacts speak.

---

## 12. Phase 2 — production hardening backlog

These are decisions intentionally **not** made for v0.2, with the conditions under which they should be revisited. Documenting this explicitly is itself a portfolio artifact — it demonstrates engineering judgment about scale and trade-offs rather than premature optimization.

| Item | When to revisit | Likely replacement |
|---|---|---|
| ChromaDB → Qdrant | At ~1M chunks or under heavy concurrent write load | Qdrant self-hosted with HNSW + filtering |
| `bm25s` → OpenSearch / Tantivy | At hundreds of thousands of chunks, or when field-aware ranking needed | OpenSearch with hybrid search plugin |
| SQLite → Postgres | When ingestion runs are concurrent or need cross-process locking | Postgres + pgvector for unified storage |
| In-process rerank → separate service | Under sustained concurrent load (10+ rps) | gRPC sidecar with batched inference |
| Plain Python ingestion → job queue | When ingestion is event-driven or sources require retries beyond simple loops | Celery / RQ with durable per-stage state |
| Mutate-in-place indexes → versioned generations | When ingestion runs while serving traffic | Blue-green index swap with atomic alias cutover |
| No ACL → tenant-aware retrieval | If the system is ever deployed for private knowledge bases | `tenant_id` filter at retrieval, ACL middleware |
| In-memory cache → Redis | When deployed across multiple service replicas | Redis with cosine-similarity vector index |
| Rule-based router → learned classifier | When rule-based misclassification rate exceeds 10% on the golden set | Fine-tuned small classifier (distilbert) |
| Markdown tables → typed table units | If table-heavy queries become a meaningful portion of traffic | Structured table store with row/column-aware retrieval |
| Full PDF parsing | After Phase 1 ships if paper queries underperform | `pymupdf4llm` + per-figure VLM captioning, full pipeline |
| Multi-turn conversation | When user telemetry suggests follow-up queries are common | Conversation state in Redis, contextual query rewriting |
| Korean-language ingestion | When extending to Korean tech (Naver Cloud docs, Upstage docs, etc.) | bge-m3 already supports it; corpus expansion only |

The principle: **none of these are wrong choices to make.** Several would be the right choice if the system's scale, concurrency profile, or threat model were different. They are correctly *not* the right choice for a single-machine, 10K-chunk, public-corpus, 4-week portfolio build.

---

## 13. Appendix — configuration defaults

The complete default configuration for Phase 1 v0.2 (subject to tuning in Week 2):

```python
# Embedding
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024
EMBEDDING_DEVICE = "mps"

# Chunking (overridable per source)
DEFAULT_CHUNK_SIZE = 1024
DEFAULT_CHUNK_OVERLAP = 128

# Contextual retrieval
CONTEXTUAL_RETRIEVAL_ENABLED = True
CONTEXTUAL_RETRIEVAL_LLM = "gemini-1.5-flash"
CONTEXTUAL_RETRIEVAL_MAX_TOKENS = 80

# Semantic cache
CACHE_ENABLED = True
CACHE_MAX_ENTRIES = 1000
CACHE_SIMILARITY_THRESHOLD = 0.95
CACHE_TTL_SECONDS = 3600  # not enforced in v0.2 (in-memory, dies on restart)

# Query router (defaults; overridable per class)
ROUTER_ENABLED = True
ROUTER_FALLBACK_CLASS = "conceptual"

# Retrieval (Conceptual / Config E defaults)
DENSE_TOP_K = 25
SPARSE_TOP_K = 25
RRF_K = 60
FUSED_TOP_K = 20
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_USE_FP16 = True
RERANK_BATCH_SIZE = 20
RERANK_CANDIDATE_MAX_TOKENS = 256
FINAL_TOP_K = 5

# Generation
PRIMARY_LLM = "gemini-1.5-flash"
PRIMARY_LLM_TEMPERATURE = 0.1
PRIMARY_LLM_MAX_TOKENS = 1024
FALLBACK_LLM = "ollama/qwen2.5"
GEMINI_TIMEOUT_SECONDS = 10
PROMPT_VERSION = "v0.2-2026-05-18"

# API
MAX_QUERY_LENGTH = 2000
RATE_LIMIT_PER_MINUTE = 20

# Storage
CHROMA_PATH = "./data/chroma"
BM25_INDEX_PATH = "./data/bm25/index.parquet"
STATE_DB_PATH = "./data/state.db"
TRACES_DB_PATH = "./data/state.db"  # same DB, traces table

# Observability
TRACING_ENABLED = True
TRACE_TO_SQLITE = True
TRACE_TO_STDOUT = True
LOG_LEVEL = "INFO"
```

---

*End of system architecture document v0.2. Implementation begins in Week 1 per the timeline in `PROJECT_BRIEF.md`.*
