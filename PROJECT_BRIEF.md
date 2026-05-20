# HF Knowledge Hub — Project Brief

| Field | Value |
|---|---|
| Project name | HF Knowledge Hub |
| Project ID | hf-knowledge-hub |
| Version | 0.1 (draft) |
| Status | Pre-build, design phase |
| Date | 2026-05-18 |
| Document owner | ML/AI Engineering |
| Document type | Project Brief / PRD |
| Related documents | `SYSTEM_ARCHITECTURE.md` |

---

## 1. Executive summary

HF Knowledge Hub is a production-grade Retrieval-Augmented Generation (RAG) system that answers technical questions about the HuggingFace ecosystem — Transformers, Diffusers, Datasets, PEFT, the Hub, the Cookbook, and the daily Papers feed — by retrieving evidence from five distinct content sources and synthesizing grounded answers with citations. Unlike the reference HuggingFace `advanced_rag` cookbook notebook, which loads a single text dataset into in-memory FAISS, this project mirrors the engineering decisions made by real production RAG systems: multi-source ingestion, multimodal content handling, persistent hybrid retrieval, cross-encoder reranking, a serving layer with streaming, a model fallback path, and continuous evaluation via RAGAS.

The system is being built as a portfolio project to demonstrate the production engineering skills that Korean AI companies (Naver, Kakao, Upstage, Samsung) hire for: not "did you call an LLM API," but "can you build a robust, observable, evaluatable retrieval system that you can actually defend in a design review."

## 2. Problem statement

The HuggingFace ecosystem is enormous and growing daily. A practitioner trying to answer a specific question — "what's the right way to do LoRA on a quantized model with Transformers v5?", "which dataset format does Datasets prefer for streaming?", "what was the contribution of the FlashAttention-3 paper?" — has to navigate documentation across at least five surfaces: the official package docs, blog posts, the Papers feed, the open-source Cookbook of recipes, and API reference pages. Each surface uses a different format (markdown, HTML, PDF, Jupyter notebooks), each is updated on a different schedule, and each contains different modalities of information (prose, code, tables, diagrams, equations).

A general-purpose chatbot answers these questions either with stale training data or with a single web search. Neither is good enough for engineering work that depends on exact API signatures, version-specific behavior, and traceable citations. The reference `advanced_rag` notebook addresses part of this — but only over one corpus, with no persistence, no evaluation, no serving, and no multimodal handling.

The gap this project fills is the engineering gap between a tutorial and a production system: ingestion at scale across heterogeneous sources, multimodal preservation, hybrid retrieval that handles both keyword and semantic queries, measurable quality, and a serving interface that other applications can call.

## 3. Goals

The system has four primary goals, in order of importance.

**Goal 1: Answer technical questions about the HuggingFace ecosystem with grounded, cited responses.** A user asking "how do I enable gradient checkpointing in Transformers?" should receive an answer that quotes the relevant doc section, names the exact method (`model.gradient_checkpointing_enable()`), and includes a citation back to the source. The system should refuse to answer rather than hallucinate when retrieval comes back empty.

**Goal 2: Demonstrate end-to-end production RAG engineering, not just LLM API consumption.** This means real persistence (ChromaDB on disk, not in-memory FAISS), real hybrid retrieval (dense + BM25 with RRF fusion), real reranking (cross-encoder, not just bi-encoder similarity), real serving (FastAPI with streaming SSE), and real evaluation (RAGAS over a held-out QA set with acceptance thresholds).

**Goal 3: Handle multimodal content correctly.** HuggingFace content is not pure text. Papers are PDFs with figures, equations, and tables. Blog posts contain architecture diagrams. Notebooks contain interleaved markdown, code, and outputs. The system must extract, caption where appropriate, preserve structure, and make all of this content retrievable.

**Goal 4: Be runnable end-to-end on a single developer machine with zero or near-zero ongoing cost.** Embeddings, reranking, and the fallback LLM all run locally on a Mac Mini M4. The primary LLM uses Gemini 1.5 Flash via the free tier of Google AI Studio. The system should be cheap enough to iterate on daily.

## 4. Non-goals

Several capabilities are explicitly out of scope for this version to keep the project tractable and the scope honest.

The system will not provide multi-turn conversational memory beyond a single follow-up; each query is treated as largely independent. It will not perform agentic multi-step retrieval (planning, tool use, self-correction loops) — those are interesting but belong in a separate "agentic RAG" project. It will not ingest non-English HuggingFace content in version 0.1, though the embedding model (bge-m3) is chosen to make a Korean-language extension straightforward in a later phase. It will not attempt to answer questions that require information outside the HuggingFace ecosystem (general ML theory questions, PyTorch internals, non-HF library APIs). It will not be deployed publicly or expose a UI in version 0.1 — the deliverable is a FastAPI service that can be called by another application or tested via cURL.

## 5. Target users

The system is designed around three user personas.

**The ML practitioner debugging a library issue.** This user has a specific, often narrow question about a HuggingFace library — a method signature, a configuration flag, a recommended pattern. They typically know the right terminology and want a fast, specific answer with a citation they can follow up on. They are the primary user.

**The applied researcher tracking the field.** This user wants to understand what a recently published paper contributed, what blog posts have been written about a technique, or how a concept (e.g., "speculative decoding") is currently being implemented. They ask broader, more conceptual questions and benefit from cross-source synthesis — when an answer combines information from a paper, a blog post, and the actual library implementation.

**The engineering reviewer evaluating this portfolio project.** Hiring managers and technical reviewers at the target companies (Naver, Kakao, Upstage, Samsung) who open the GitHub repo expecting to see production engineering practice, not a tutorial replay. For this user, the documents — this brief, the architecture document, the evaluation results — are themselves part of the deliverable.

## 6. Use cases

The system supports four core use cases in version 0.1.

The first is **single-shot question answering**: a user submits a question, the system returns a complete answer with citations, suitable for an integration where the calling application doesn't care about token-level streaming.

The second is **streaming question answering**: identical functionality, but tokens are streamed back via Server-Sent Events. This is what a chat UI built on top of the system would use, and demonstrates that the serving layer can handle long-running connections correctly.

The third is **source attribution**: every answer includes citations to the documents that informed it, including source type (docs/blog/paper/cookbook/api), document title, and a stable identifier. This makes the system auditable and trustworthy.

The fourth is **evaluation transparency**: the system exposes its RAGAS evaluation results in the repository, including faithfulness, context recall, and answer relevancy scores across different retrieval configurations. This use case is for the reviewer persona — the artifact is the comparison table, not the runtime behavior.

## 7. Success metrics

Project success is defined across three axes — answer quality, system performance, and engineering completeness — each with quantitative thresholds.

| Dimension | Metric | Target |
|---|---|---|
| Quality | RAGAS faithfulness | ≥ 0.85 |
| Quality | RAGAS context recall | ≥ 0.75 |
| Quality | RAGAS answer relevancy | ≥ 0.80 |
| Quality | Refusal rate on out-of-scope queries | ≥ 0.90 |
| Performance | p50 end-to-end latency | ≤ 1.5s |
| Performance | p95 end-to-end latency | ≤ 3.5s |
| Performance | Cost per query (primary LLM) | ≤ $0.001 |
| Coverage | Ingested documents | ≥ 5,000 |
| Coverage | Distinct sources | ≥ 5 |
| Engineering | Test coverage on retrieval + ingestion | ≥ 70% |
| Engineering | All endpoints documented in OpenAPI | 100% |

The quality metrics are computed against `m-ric/huggingface_doc_qa_eval` plus a hand-curated golden set of approximately 30 questions written to cover edge cases (multi-source synthesis, out-of-scope refusal, exact-API-signature lookup). The performance metrics are measured on the developer's Mac Mini M4 with a warm cache.

## 8. Scope and phasing

The project is divided into two phases. Phase 1 is the version 0.1 release described by this brief. Phase 2 is a backlog of enhancements that are intentionally deferred.

Phase 1 covers ingestion from five sources, multimodal content extraction (text, code, tables, image captions via VLM), persistent hybrid retrieval, cross-encoder reranking, primary and fallback LLM paths, FastAPI service with `/ask` and `/ask/stream` endpoints, RAGAS evaluation harness, and the documentation set (this brief, the architecture document, the README, and an evaluation report).

Phase 2 is explicitly deferred and includes: Korean-language content support, agentic multi-step retrieval, multi-turn conversation memory, a Gradio or web UI, deployment to a cloud environment, daily incremental ingestion via a scheduled job, feedback collection from real users, and fine-tuning the reranker on collected query-document feedback pairs.

## 9. Constraints and assumptions

The project operates under several hard constraints. All compute for ingestion, embedding, and reranking must run on the developer's Mac Mini M4 (16GB unified memory). The primary LLM is accessed via Google AI Studio's free tier, which has rate limits that effectively cap evaluation runs to a few hundred queries per day. No paid infrastructure (managed vector DB, paid API tier) is in budget. The project must be completable in approximately four weeks of focused work, alongside other portfolio activities.

The project assumes that the HuggingFace content remains publicly accessible without authentication, that the `m-ric/huggingface_doc` and `m-ric/huggingface_doc_qa_eval` datasets remain available on the Hub, and that Google AI Studio continues to offer a usable free tier through the build window. If any of these assumptions break, the architecture supports graceful degradation: the fallback LLM (Ollama qwen2.5) covers an API outage, and any single source dropping out only degrades coverage rather than breaking the system.

## 10. Risks and mitigations

Five risks are tracked at the project level.

The first risk is **retrieval quality being insufficient to hit the RAGAS thresholds**. Mitigation: the project budget includes a full week dedicated to retrieval tuning (chunk size sweeps, top-k sweeps, with/without reranker comparisons) before moving on to evaluation. If thresholds still aren't hit, the acceptance criteria are documented as a deliverable in their own right — knowing the achievable score on this corpus is itself valuable information.

The second risk is **multimodal extraction proving more expensive than anticipated**, particularly PDF parsing of papers. Mitigation: a tiered approach where Phase 1 starts with abstract-only ingestion of papers (cheap, high-quality text) and only moves to full PDF parsing if time permits. The architecture is designed so this is a configuration change, not a refactor.

The third risk is **Gemini API rate limits or quota changes blocking evaluation**. Mitigation: the fallback to local Ollama is first-class. RAGAS evaluation can run end-to-end on local models if needed, at the cost of slower throughput and potentially lower scores.

The fourth risk is **stale or contradictory content across sources** — e.g., a blog post recommending a pattern that the current docs deprecate. Mitigation: every document carries a `date` field in metadata, and the retrieval layer supports a recency boost. The system also prefers official docs over blog posts when both surface, via a small static priority weight in the fusion step.

The fifth risk is **scope creep**, particularly the temptation to add a chat UI or agentic features mid-build. Mitigation: this brief is the contract. Anything not in Phase 1 goes in the Phase 2 backlog and waits.

## 11. Timeline

The build is planned across four weeks, with checkpoints at the end of each week.

Week 1 is ingestion. By end of week, all five sources are loaded, parsed, deduplicated, chunked, and stored in ChromaDB and the BM25 index. The metadata schema is finalized and populated. A smoke-test script can retrieve documents from each source by ID.

Week 2 is retrieval. By end of week, hybrid search (dense + BM25 + RRF) is wired up, the reranker is integrated, and metadata filtering works. A notebook compares dense-only / hybrid / hybrid+rerank on a small set of representative queries to validate that quality improves at each step.

Week 3 is generation and serving. By end of week, Gemini Flash is wired in with the fallback to Ollama, the prompt template is finalized, the FastAPI service is running with `/ask` and `/ask/stream`, and a Docker image is built. The full end-to-end path returns grounded answers with citations.

Week 4 is evaluation and documentation. By end of week, RAGAS has run over the full eval set across at least four configuration variants, the comparison table is in the README, the system card section of the architecture document is complete, and the repository is publishable.

## 12. Open questions

A handful of decisions are deliberately deferred until they need to be made during the build.

The first is whether to use a vision-language model for image captioning at ingestion time, and if so, whether to use Gemini Flash (consumes the same API quota as runtime queries) or a small local VLM (slower ingestion but no quota impact). The decision will be made in Week 1 based on a small benchmark.

The second is whether to use semantic chunking (chunk boundaries determined by embedding similarity) or stick with recursive character splitting. The default is recursive, but if recall on long-form blog posts is poor, semantic chunking will be evaluated.

The third is whether the system should expose a `/feedback` endpoint in Phase 1 to start collecting thumbs-up/thumbs-down data even before there are real users. Leaning yes, because the endpoint and the SQLite table behind it are trivial to add and will be valuable in Phase 2.

These questions are flagged here rather than answered prematurely; they will be resolved with reference to actual data during the build.

---

*End of project brief. For implementation details, refer to `SYSTEM_ARCHITECTURE.md`.*
