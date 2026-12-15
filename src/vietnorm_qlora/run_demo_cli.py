"""CLI launcher for the safe VietNorm-QLoRA Gradio web demo (Issue #19)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter_evaluator import SUPPORTED_SUBSET_SIZES
from .benchmark_protocol import BenchmarkProtocolError
from .demo import (
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DemoInferenceEngine,
    build_gradio_blocks,
    discover_adapters_in_root,
    load_locked_demo_spec,
    resolve_demo_adapters,
)
from .inference import SUPPORTED_PRECISIONS

DEFAULT_BENCHMARK_MANIFEST = Path("benchmarks/v1-l4/benchmark_manifest.json")
DEFAULT_ADAPTER_REGISTRY = Path("benchmarks/v1-l4/selected_adapters_1k_3k_5k.json")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Launch safe Gradio demo for VietNorm-QLoRA.")
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=DEFAULT_BENCHMARK_MANIFEST,
        help="Path to frozen benchmark_manifest.json",
    )
    p.add_argument(
        "--adapter-registry",
        type=Path,
        default=DEFAULT_ADAPTER_REGISTRY,
        help="Path to locked selected_adapters_1k_3k_5k.json",
    )
    p.add_argument(
        "--adapters-root",
        type=Path,
        help="Optional directory holding 1000/, 3000/, 5000/ adapter subfolders",
    )
    p.add_argument("--adapter-1000", type=Path, help="Path to verified QLoRA 1k adapter")
    p.add_argument("--adapter-3000", type=Path, help="Path to verified QLoRA 3k adapter")
    p.add_argument("--adapter-5000", type=Path, help="Path to verified QLoRA 5k adapter")
    p.add_argument("--precision", choices=SUPPORTED_PRECISIONS, default="nf4")
    p.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    p.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help="Lock/queue timeout seconds for single-GPU inference (default: %(default)s)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Enable Gradio public share link (Colab)")
    p.add_argument(
        "--confirm-public-share",
        action="store_true",
        help="Explicit opt-in required alongside --share before opening a public Gradio link",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify locked manifest and local adapter hashes on CPU and exit",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_input_chars < 1:
        parser.error("--max-input-chars must be >= 1")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be > 0")
    if args.share and not args.confirm_public_share:
        print(
            "error: --share requires explicit --confirm-public-share before opening a public Gradio URL."
        )
        return 2

    try:
        locked_spec = load_locked_demo_spec(args.benchmark_manifest, args.adapter_registry)
        discovered = discover_adapters_in_root(args.adapters_root)
        explicit = {
            1000: args.adapter_1000 or discovered[1000],
            3000: args.adapter_3000 or discovered[3000],
            5000: args.adapter_5000 or discovered[5000],
        }
        for size in SUPPORTED_SUBSET_SIZES:
            if explicit[size] is not None and not explicit[size].is_dir():
                raise FileNotFoundError(f"Adapter directory for {size} not found: {explicit[size]}")
        adapters = resolve_demo_adapters(explicit, locked_spec=locked_spec)
    except (BenchmarkProtocolError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 2

    if args.verify_only:
        summary = {
            "status": "verified",
            "base_model": locked_spec["base_model"]["identifier"],
            "revision": locked_spec["base_model"]["revision"],
            "verified_adapters": sorted(adapters.keys()),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    engine = DemoInferenceEngine(
        locked_spec=locked_spec,
        adapters=adapters,
        precision=args.precision,
        max_input_chars=args.max_input_chars,
        request_timeout_seconds=args.request_timeout,
    )
    try:
        engine.load()
    except (BenchmarkProtocolError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2

    demo = build_gradio_blocks(engine)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, show_api=False)
    return 0
