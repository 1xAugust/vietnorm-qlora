"""CLI entry point for the untuned Qwen2.5-1.5B-Instruct baseline (Issue #12)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.baseline_runner import SUPPORTED_PRECISIONS, run_untuned_qwen_baseline
from vietnorm_qlora.benchmark_protocol import BenchmarkProtocolError


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Run untuned Qwen2.5-1.5B-Instruct baseline under frozen benchmark protocol"
    )
    p.add_argument("--benchmark-manifest", type=Path, required=True)
    p.add_argument("--reference-split", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--run-id", help="Optional explicit run_id recorded in baseline_run_manifest.json"
    )
    p.add_argument(
        "--precision",
        choices=SUPPORTED_PRECISIONS,
        default="nf4",
        help="nf4 matches QLoRA base quantization for apples-to-apples adapter comparison (default: %(default)s)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Safely resume an incomplete baseline run without duplicating predictions",
    )

    args = p.parse_args(argv)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        summary = run_untuned_qwen_baseline(
            benchmark_manifest_path=args.benchmark_manifest,
            reference_split_path=args.reference_split,
            output_dir=args.out,
            split=args.split,
            precision=args.precision,
            batch_size=args.batch_size,
            resume=args.resume,
            run_id=args.run_id,
            repo_root=Path(__file__).resolve().parents[1],
            command_argv=raw_argv,
        )
    except (BenchmarkProtocolError, FileExistsError, ValueError) as exc:
        print(f"Baseline runner error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
