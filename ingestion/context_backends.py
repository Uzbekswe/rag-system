"""§4.8 contextual-retrieval backends — 4.5c.

Three concrete backends and a factory. All heavy deps (vllm, google-genai,
urllib) are imported inside method bodies so this file is importable on
the local Mac dev venv without any of them installed.

ContextBackend Protocol
    generate_contexts(prompts) → contexts, same order guaranteed.

VESSLBatchBackend  — production (A100 vLLM offline batch, 4.5b proven)
OllamaBackend      — local dev / CI (calls /v1/chat/completions per prompt)
GeminiBackend      — Gemini Flash; rate-limit aware (0.25 s sleep)

get_backend(name)  — factory keyed to settings.CONTEXTUAL_RETRIEVAL_BACKEND
"""
from __future__ import annotations

import time
from typing import Protocol, runtime_checkable


# --------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------- #

@runtime_checkable
class ContextBackend(Protocol):
    """Backend that generates situating contexts for a batch of prompts.

    Callers build the prompts; backends own only the LLM transport layer.
    Same-order guarantee: len(return) == len(prompts) always.
    """

    def generate_contexts(self, prompts: list[str]) -> list[str]:
        """Takes N prompts, returns N context strings. Same order guaranteed."""
        ...


# --------------------------------------------------------------------- #
# VESSLBatchBackend
# --------------------------------------------------------------------- #

class VESSLBatchBackend:
    """vLLM offline batch inference on VESSL A100.

    Production backend for Phase 1. Usage pattern proven in 4.5b:
      llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="float16")
      outputs = llm.generate(prompts, SamplingParams(...))

    vLLM is NOT installed in the local dev venv (Mac Mini). The import
    is deferred inside generate_contexts so this file stays importable
    without it. On the VESSL A100 job, `vllm` is a required dep.
    """

    def generate_contexts(self, prompts: list[str]) -> list[str]:
        from vllm import LLM, SamplingParams  # noqa: PLC0415  # lazy: not in local dev

        from config import settings  # noqa: PLC0415

        llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="float16")
        params = SamplingParams(
            max_tokens=settings.CONTEXTUAL_RETRIEVAL_VLLM_MAX_TOKENS,
            temperature=settings.CONTEXTUAL_RETRIEVAL_VLLM_TEMPERATURE,
        )
        outputs = llm.generate(prompts, params)
        return [o.outputs[0].text.strip() for o in outputs]


# --------------------------------------------------------------------- #
# OllamaBackend
# --------------------------------------------------------------------- #

class OllamaBackend:
    """Local Ollama via /v1/chat/completions — one prompt at a time.

    Ollama doesn't support true batching; we loop. Suitable for local
    dev and CI where latency is less critical than not needing a GPU.

    On connection error: raises RuntimeError with a clear "Ollama not
    running" message so the developer knows exactly what to fix.
    """

    def generate_contexts(self, prompts: list[str]) -> list[str]:
        import json  # noqa: PLC0415
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        from config import settings  # noqa: PLC0415

        base = settings.CONTEXTUAL_RETRIEVAL_LOCAL_URL.rstrip("/")
        url = f"{base}/v1/chat/completions"
        model = settings.CONTEXTUAL_RETRIEVAL_LLM

        results: list[str] = []
        for prompt in prompts:
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": settings.CONTEXTUAL_RETRIEVAL_VLLM_MAX_TOKENS,
                "temperature": settings.CONTEXTUAL_RETRIEVAL_VLLM_TEMPERATURE,
            }).encode("utf-8")

            req = urllib.request.Request(
                url, data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read())
                results.append(
                    data["choices"][0]["message"]["content"].strip()
                )
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Ollama not running at {base} (or connection refused). "
                    f"Start Ollama with `ollama serve` before running ingestion "
                    f"with backend='ollama'. Underlying error: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Ollama backend error at {url}: {exc}"
                ) from exc

        return results


# --------------------------------------------------------------------- #
# GeminiBackend
# --------------------------------------------------------------------- #

class GeminiBackend:
    """Gemini Flash via google-genai SDK.

    Reserved for high-value sources (paper, api_ref) or as an emergency
    fallback when VESSL is unavailable.

    Rate-limit aware: sleeps 0.25 s between calls to stay under free-tier
    limits (~4 RPM sustained). Set GOOGLE_API_KEY in .env.

    On API error: raises RuntimeError with response details so the
    caller's try/except can log and apply the failure-rate guard.
    """

    _SLEEP_S: float = 0.25

    def generate_contexts(self, prompts: list[str]) -> list[str]:
        from google import genai  # noqa: PLC0415

        from config import settings  # noqa: PLC0415

        client = genai.Client(api_key=settings.require_google_api_key())
        model = settings.CONTEXTUAL_RETRIEVAL_LLM

        results: list[str] = []
        for i, prompt in enumerate(prompts):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                results.append(resp.text.strip())
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Gemini API error on prompt {i}: {exc}"
                ) from exc
            if i < len(prompts) - 1:   # no sleep after last call
                time.sleep(self._SLEEP_S)

        return results


# --------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------- #

_VALID_BACKENDS = ("vessl_batch", "ollama", "gemini")


def get_backend(backend_name: str) -> ContextBackend:
    """Return a ContextBackend instance for the given name.

    backend_name matches settings.CONTEXTUAL_RETRIEVAL_BACKEND:
      "vessl_batch" → VESSLBatchBackend()
      "ollama"      → OllamaBackend()
      "gemini"      → GeminiBackend()

    Raises ValueError for unknown names (fail loud — Rule 12).
    """
    if backend_name == "vessl_batch":
        return VESSLBatchBackend()
    if backend_name == "ollama":
        return OllamaBackend()
    if backend_name == "gemini":
        return GeminiBackend()
    raise ValueError(
        f"Unknown contextual-retrieval backend {backend_name!r}. "
        f"Valid options: {', '.join(_VALID_BACKENDS)}"
    )
