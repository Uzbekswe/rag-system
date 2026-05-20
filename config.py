"""Centralized configuration for HF Knowledge Hub.

Defaults mirror Section 13 (Appendix) of SYSTEM_ARCHITECTURE_UPDATED.md
key-for-key. Override any value via environment variables or a `.env`
file at the project root.

Usage:
    from config import settings
    print(settings.EMBEDDING_MODEL)
    settings.ensure_data_dirs()  # call once at startup

Secrets (e.g. GOOGLE_API_KEY) have no defaults and MUST come from the
environment. Accessing them when unset raises at attribute access — fail
loud (Rule 12), not silently with None at request time.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root resolves to the directory containing this file. All data
# paths are derived from here so the app is location-independent.
PROJECT_ROOT: Path = Path(__file__).resolve().parent


def _detect_device() -> str:
    """Pick the best available torch device: MPS → CUDA → CPU.

    Lazy import on purpose — config.py is imported by storage tests and
    CLI tools that have no business loading torch (~hundreds of MB). The
    factory only runs when EMBEDDING_DEVICE is not overridden via env.

    Falls back to "cpu" if torch isn't installed (e.g. minimal test
    environments). Production envs always have torch via sentence-
    transformers; the ImportError branch never triggers there.
    """
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Settings(BaseSettings):
    """Flat settings object — one key per Appendix §13 entry.

    Why flat: the architecture appendix is the source of truth and is
    itself flat. Nesting would force readers to translate between the
    two layouts. Diffing this file against the appendix should be
    trivial.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ---------------------------------------------------------------- #
    # Embedding (Section 2, 4.8)
    # ---------------------------------------------------------------- #
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DIM: int = 1024
    # Default is detected at startup via _detect_device(); env override
    # still wins (e.g. EMBEDDING_DEVICE=cpu to force CPU for debugging).
    EMBEDDING_DEVICE: Literal["cpu", "mps", "cuda"] = Field(default_factory=_detect_device)

    # ---------------------------------------------------------------- #
    # Chunking — defaults; per-source values live in the loaders (4.2-4.6)
    # ---------------------------------------------------------------- #
    DEFAULT_CHUNK_SIZE: int = 1024
    DEFAULT_CHUNK_OVERLAP: int = 128

    # ---------------------------------------------------------------- #
    # Contextual retrieval (Section 4.8)
    # ---------------------------------------------------------------- #
    CONTEXTUAL_RETRIEVAL_ENABLED: bool = True
    CONTEXTUAL_RETRIEVAL_LLM: str = "gemini-1.5-flash"
    CONTEXTUAL_RETRIEVAL_MAX_TOKENS: int = 80
    # If contextual-call failure rate exceeds this, ingestion halts (4.8).
    CONTEXTUAL_RETRIEVAL_MAX_FAILURE_RATE: float = 0.05

    # Backend selection: "vessl_batch" | "ollama" | "gemini"
    # vessl_batch = production (A100 vLLM offline batch, wired in 4.5c)
    # ollama      = local dev / CI (requires Ollama running locally)
    # gemini      = Gemini Flash fallback (high-value sources: paper, api_ref)
    CONTEXTUAL_RETRIEVAL_BACKEND: str = "vessl_batch"

    # vLLM-specific params (VESSLBatchBackend, proven in 4.5b)
    CONTEXTUAL_RETRIEVAL_VLLM_MAX_TOKENS: int = 80
    CONTEXTUAL_RETRIEVAL_VLLM_TEMPERATURE: float = 0.0

    # Ollama endpoint for local dev (OllamaBackend)
    CONTEXTUAL_RETRIEVAL_LOCAL_URL: str = "http://localhost:11434"

    # ---------------------------------------------------------------- #
    # Semantic query cache (Section 5.1)
    # ---------------------------------------------------------------- #
    CACHE_ENABLED: bool = True
    CACHE_MAX_ENTRIES: int = 1000
    CACHE_SIMILARITY_THRESHOLD: float = 0.95
    # TTL is not enforced in v0.2 (in-memory cache dies on restart);
    # kept here for forward-compat with the Phase 2 Redis backend.
    CACHE_TTL_SECONDS: int = 3600

    # ---------------------------------------------------------------- #
    # Query router (Section 5.2)
    # ---------------------------------------------------------------- #
    ROUTER_ENABLED: bool = True
    ROUTER_FALLBACK_CLASS: str = "conceptual"

    # ---------------------------------------------------------------- #
    # Retrieval — Config E / conceptual defaults (Sections 5.3-5.7)
    # ---------------------------------------------------------------- #
    DENSE_TOP_K: int = 25
    SPARSE_TOP_K: int = 25
    RRF_K: int = 60
    FUSED_TOP_K: int = 20
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANK_USE_FP16: bool = True
    RERANK_BATCH_SIZE: int = 20
    RERANK_CANDIDATE_MAX_TOKENS: int = 256
    FINAL_TOP_K: int = 5

    # ---------------------------------------------------------------- #
    # Generation (Sections 6.1, 6.2)
    # ---------------------------------------------------------------- #
    PRIMARY_LLM: str = "gemini-1.5-flash"
    PRIMARY_LLM_TEMPERATURE: float = 0.1
    PRIMARY_LLM_MAX_TOKENS: int = 1024
    FALLBACK_LLM: str = "ollama/qwen2.5"
    GEMINI_TIMEOUT_SECONDS: int = 10
    PROMPT_VERSION: str = "v0.2-2026-05-18"

    # Secrets / external endpoints — populate via .env, never commit.
    GOOGLE_API_KEY: str | None = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # ---------------------------------------------------------------- #
    # API (Section 8)
    # ---------------------------------------------------------------- #
    MAX_QUERY_LENGTH: int = 2000
    RATE_LIMIT_PER_MINUTE: int = 20
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ---------------------------------------------------------------- #
    # Storage paths (Section 4.12)
    # ---------------------------------------------------------------- #
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    CHROMA_PATH: Path = Field(default=PROJECT_ROOT / "data" / "chroma")
    CHROMA_COLLECTION: str = "hf_knowledge_hub"
    BM25_INDEX_PATH: Path = Field(
        default=PROJECT_ROOT / "data" / "bm25" / "index.parquet"
    )
    STATE_DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "state.db")
    # Same physical SQLite file as state; separate alias because Section 7.3
    # treats the traces table as logically distinct.
    TRACES_DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "state.db")

    # Startup consistency check tolerance (Section 4.12): /ready returns 503
    # when chroma_count vs sqlite_chunk_sum vs bm25_count diverge by more
    # than this percentage.
    CONSISTENCY_CHECK_TOLERANCE_PCT: float = 1.0

    # ---------------------------------------------------------------- #
    # Observability (Section 7)
    # ---------------------------------------------------------------- #
    TRACING_ENABLED: bool = True
    TRACE_TO_SQLITE: bool = True
    TRACE_TO_STDOUT: bool = True
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ---------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------- #
    def ensure_data_dirs(self) -> None:
        """Create persistent data directories if missing.

        Call once at process startup (ingestion entrypoint, FastAPI
        lifespan). Idempotent.
        """
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        self.BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.STATE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    def require_google_api_key(self) -> str:
        """Return GOOGLE_API_KEY or raise. Use at LLM-call sites, not at import.

        Fail loud (Rule 12) — surfacing a missing key at the call site with a
        clear error beats a silent None propagating into a 500 later.
        """
        if not self.GOOGLE_API_KEY:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Add it to .env or export it before "
                "starting the service. The primary LLM cannot be called without it."
            )
        return self.GOOGLE_API_KEY


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings singleton.

    Cached so env parsing happens once. Tests can clear via
    `get_settings.cache_clear()` after monkey-patching env vars.
    """
    return Settings()


# Module-level convenience handle. Most call sites should use this; tests
# that need to override env should use `get_settings.cache_clear()` and
# re-import or call `get_settings()` directly.
settings: Settings = get_settings()
