"""Central configuration for HF Knowledge Hub.

All fields are env-overridable via environment variables or a .env file.
Usage:
    from config import settings
    print(settings.EMBEDDING_DEVICE)
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_device() -> str:
    """Return the best available torch device, falling back to 'cpu'."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Embedding ──────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DIM: int = 1024
    EMBEDDING_DEVICE: str = Field(default_factory=_detect_device)
    EMBEDDING_BATCH_SIZE: int = 32

    # ── Chunking ───────────────────────────────────────────────────────────
    DEFAULT_CHUNK_SIZE: int = 1024
    DEFAULT_CHUNK_OVERLAP: int = 128

    # ── Contextual retrieval ───────────────────────────────────────────────
    CONTEXTUAL_RETRIEVAL_ENABLED: bool = False
    CONTEXTUAL_RETRIEVAL_LLM: str = "gemini-1.5-flash"
    CONTEXTUAL_RETRIEVAL_LOCAL_LLM: str = "ollama/qwen2.5"
    CONTEXTUAL_RETRIEVAL_MAX_TOKENS: int = 80
    CONTEXTUAL_RETRIEVAL_USE_LOCAL: bool = True
    CONTEXTUAL_RETRIEVAL_LOCAL_URL: str = "http://localhost:11434"
    # "ollama" | "transformers" | "gemini"
    CONTEXTUAL_RETRIEVAL_BACKEND: str = "ollama"

    # ── Retrieval ──────────────────────────────────────────────────────────
    DENSE_TOP_K: int = 25
    SPARSE_TOP_K: int = 25
    RRF_K: int = 60
    FUSED_TOP_K: int = 20
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    FINAL_TOP_K: int = 5

    # ── Generation ─────────────────────────────────────────────────────────
    PRIMARY_LLM: str = "gemini-1.5-flash"
    PRIMARY_LLM_TEMPERATURE: float = 0.1
    PRIMARY_LLM_MAX_TOKENS: int = 1024
    FALLBACK_LLM: str = "ollama/qwen2.5"
    GEMINI_TIMEOUT_SECONDS: int = 10

    # ── Storage ────────────────────────────────────────────────────────────
    CHROMA_PATH: str = "./data/chroma"
    BM25_INDEX_PATH: str = "./data/bm25/index.parquet"
    STATE_DB_PATH: str = "./data/state.db"
    COOKBOOK_REPO_PATH: str = "./data/cookbook"

    # ── API ────────────────────────────────────────────────────────────────
    MAX_QUERY_LENGTH: int = 2000
    RATE_LIMIT_PER_MINUTE: int = 20

    # ── Observability ──────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    # ── Secrets ────────────────────────────────────────────────────────────
    GOOGLE_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # ── VESSL ──────────────────────────────────────────────────────────────
    VESSL_ORG: str = ""
    VESSL_PROJECT: str = ""
    VESSL_JOB_IMAGE: str = ""
    VESSL_CLUSTER: str = "default"


settings = Settings()
