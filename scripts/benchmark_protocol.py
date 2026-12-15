"""CLI entry point for freezing benchmark protocol and running the CPU Identity Baseline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.benchmark_protocol import (
    BenchmarkProtocolError,
    evaluate_predictions_file,
    freeze_benchmark_manifest,
    run_identity_baseline,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze VietNorm-QLoRA benchmark protocol and evaluate against frozen contract"
    )
    subs = parser.add_subparsers(dest="command", required=True)

    p_freeze = subs.add_parser("freeze", help="Freeze benchmark_manifest.json exclusively")
    p_freeze.add_argument("--data-dir", type=Path, required=True)
    p_freeze.add_argument("--out", type=Path, required=True)

    p_id = subs.add_parser(
        "identity", help="Run deterministic CPU identity baseline on frozen manifest"
    )
    p_id.add_argument("--data-dir", type=Path, required=True)
    p_id.add_argument("--benchmark-manifest", type=Path, required=True)
    p_id.add_argument("--split", choices=("dev", "test"), default="test")
    p_id.add_argument("--out", type=Path, required=True)

    p_eval = subs.add_parser(
        "evaluate", help="Evaluate predictions against frozen benchmark manifest"
    )
    p_eval.add_argument("--predictions", type=Path, required=True)
    p_eval.add_argument("--benchmark-manifest", type=Path, required=True)
    p_eval.add_argument("--reference-split", type=Path, required=True)
    p_eval.add_argument("--split", choices=("dev", "test"), default="test")
    p_eval.add_argument("--baseline-name", default="system")
    p_eval.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            freeze_benchmark_manifest(args.data_dir, out_path=args.out)
            print(f"Wrote frozen benchmark manifest: {args.out}")
        elif args.command == "identity":
            summary = run_identity_baseline(
                args.data_dir,
                benchmark_manifest_path=args.benchmark_manifest,
                output_dir=args.out,
                split=args.split,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.command == "evaluate":
            summary = evaluate_predictions_file(
                args.predictions,
                args.benchmark_manifest,
                reference_split_path=args.reference_split,
                output_path=args.out,
                split=args.split,
                baseline_name=args.baseline_name,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    except (BenchmarkProtocolError, FileExistsError) as exc:
        print(f"Benchmark protocol error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
