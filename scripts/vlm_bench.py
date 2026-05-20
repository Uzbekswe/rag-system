#!/usr/bin/env python3
"""VLM benchmark — caption images referenced by blog chunks using Qwen2-VL-2B.

Loads image URLs from ChromaDB blog chunks, downloads each image, runs it
through Qwen2-VL-2B-Instruct, and saves captions to vlm_bench_results.json.

Usage:
    python scripts/vlm_bench.py                 # default: up to 100 images
    python scripts/vlm_bench.py --limit 20

Requirements:
    transformers, torch, pillow, requests — NOT in the local dev venv.
    Run inside the full VESSL/GPU environment:
        pip install transformers torch pillow requests

Output:
    - Per-image line: URL | caption (120-char truncated)
    - scripts/vlm_bench_results.json with all results
    - Summary: image count, avg latency, cost note
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_RESULTS_PATH = Path(__file__).parent / "vlm_bench_results.json"
_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
_CAPTION_PROMPT = "Describe this image concisely in one or two sentences."
_CAPTION_MAX_TOKENS = 128


# --------------------------------------------------------------------- #
# Image URL extraction from ChromaDB
# --------------------------------------------------------------------- #

def _load_image_urls(chroma, limit: int) -> list[str]:
    """Return up to `limit` unique image URLs from blog chunks in ChromaDB.

    Blog chunks store `referenced_images` as a JSON-encoded list (e.g.
    '["https://..."]'). Chunks with no images have '[]' or a missing key.
    We fetch chunks with source_type="blog" and filter in Python.
    """
    # Fetch a broad slice of blog chunks; extract URLs until we hit `limit`.
    # Use a 20× internal multiplier since most blog chunks carry no images.
    internal_limit = min(limit * 20, 2000)
    try:
        raw = chroma._collection.get(  # type: ignore[attr-defined]
            where={"source_type": "blog"},
            limit=internal_limit,
            include=["metadatas"],
        )
    except Exception:  # noqa: BLE001
        # Chroma version without where-on-get — fall back to unfiltered.
        raw = chroma._collection.get(  # type: ignore[attr-defined]
            limit=internal_limit,
            include=["metadatas"],
        )

    seen: set[str] = set()
    urls: list[str] = []
    for meta in (raw.get("metadatas") or []):
        if len(urls) >= limit:
            break
        ref_raw = meta.get("referenced_images", "[]")
        if not ref_raw or ref_raw == "[]":
            continue
        # Deserialize JSON-encoded list stored by _serialize_metadata
        try:
            image_list: list[str] = json.loads(ref_raw)
        except (json.JSONDecodeError, TypeError):
            continue
        for url in image_list:
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
                if len(urls) >= limit:
                    break

    return urls


# --------------------------------------------------------------------- #
# Image download
# --------------------------------------------------------------------- #

def _download_image(url: str):  # -> PIL.Image.Image | None
    """Download an image from `url`. Returns PIL Image or None on error.

    PIL is lazy-imported so this file stays importable in the local dev
    venv (which doesn't have pillow installed).
    """
    try:
        import requests  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415
        from io import BytesIO  # noqa: PLC0415

        resp = requests.get(url, timeout=15, stream=True)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] download failed for {url!r}: {exc}", file=sys.stderr)
        return None


# --------------------------------------------------------------------- #
# VLM inference
# --------------------------------------------------------------------- #

def _load_model():
    """Lazy-load Qwen2-VL-2B-Instruct model and processor.

    Heavy imports (transformers, torch) are deferred here so `--help`
    and unit tests work without these packages installed.

    Returns (model, processor).
    """
    import torch  # noqa: PLC0415
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration  # noqa: PLC0415

    print(f"Loading {_MODEL_ID}…", flush=True)
    processor = AutoProcessor.from_pretrained(_MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        _MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    return model, processor


def _caption_image(model, processor, image) -> str:
    """Run Qwen2-VL inference on a PIL Image. Returns the caption string."""
    import torch  # noqa: PLC0415

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": _CAPTION_PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[image], padding=True, return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=_CAPTION_MAX_TOKENS)

    # Slice off the prompt tokens; decode only the generated portion.
    generated = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


# --------------------------------------------------------------------- #
# Main benchmark loop
# --------------------------------------------------------------------- #

def run_bench(limit: int) -> list[dict[str, Any]]:
    """Run the full VLM benchmark. Returns list of result dicts."""
    import os  # noqa: PLC0415
    os.environ.setdefault("CONTEXTUAL_RETRIEVAL_ENABLED", "false")

    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()
    chroma = get_chroma_store()

    print(f"Collecting up to {limit} image URLs from ChromaDB blog chunks…")
    urls = _load_image_urls(chroma, limit)
    if not urls:
        print("No image URLs found in ChromaDB blog chunks.", file=sys.stderr)
        print(
            "Tip: run ingestion first — "
            "`python ingestion/run_ingestion.py --sources hf_blog --limit 20`"
        )
        return []

    print(f"Found {len(urls)} unique image URL(s). Loading model…")
    model, processor = _load_model()

    results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for i, url in enumerate(urls, 1):
        print(f"\n[{i}/{len(urls)}] {url}")
        image = _download_image(url)
        if image is None:
            results.append({"url": url, "caption": None, "error": "download_failed", "latency_s": None})
            continue

        t0 = time.time()
        try:
            caption = _caption_image(model, processor, image)
            elapsed = time.time() - t0
            latencies.append(elapsed)
            truncated = caption[:120] + ("…" if len(caption) > 120 else "")
            print(f"  caption: {truncated}")
            results.append({"url": url, "caption": caption, "latency_s": round(elapsed, 3)})
        except Exception as exc:  # noqa: BLE001
            elapsed = time.time() - t0
            print(f"  [WARN] VLM inference failed: {exc}", file=sys.stderr)
            results.append({"url": url, "caption": None, "error": str(exc), "latency_s": round(elapsed, 3)})

    return results


def _print_summary(results: list[dict[str, Any]]) -> None:
    """Print benchmark summary stats."""
    latencies = [r["latency_s"] for r in results if r.get("latency_s") is not None]
    errors = sum(1 for r in results if r.get("caption") is None)
    print("\n" + "=" * 60)
    print("VLM BENCH SUMMARY")
    print(f"  images_processed:  {len(results)}")
    print(f"  captions_ok:       {len(results) - errors}")
    print(f"  errors:            {errors}")
    if latencies:
        avg = sum(latencies) / len(latencies)
        print(f"  avg_latency_s:     {avg:.2f}")
    print("  cost:              $0.00 — OSS model (Qwen2-VL-2B-Instruct)")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="vlm_bench.py",
        description=(
            "Caption images from HF blog chunks using Qwen2-VL-2B-Instruct. "
            "Requires transformers, torch, pillow (not in local dev venv)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of image URLs to process (default: 100).",
    )
    args = parser.parse_args()

    results = run_bench(args.limit)

    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResults saved to {_RESULTS_PATH}")

    _print_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
