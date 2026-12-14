"""CLI entry point for freezing benchmark protocol and running the CPU Identity Baseline."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.benchmark_protocol import (
    BenchmarkProtocolError,
    build_benchmark_manifest,
    evaluate_predictions_file,
    run_identity_baseline,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze VietNorm-QLoRA benchmark protocol and run CPU Identity Baseline"
    )
    subs = parser.add_subparsers(dest="command", required=True)

    p_freeze = subs.add_parser("freeze", help="Freeze benchmark_manifest.json from audited data")
    p_freeze.add_argument("--data-dir", type=Path, required=True)
    p_freeze.add_argument("--out", type=Path, required=True)

    p_id = subs.add_parser("identity", help="Run deterministic CPU identity baseline")
    p_id.add_argument("--data-dir", type=Path, required=True)
    p_id.add_argument("--split", choices=("dev", "test"), default="test")
    p_id.add_argument("--out", type=Path, required=True)

    p_eval = subs.add_parser("evaluate", help="Evaluate predictions against frozen benchmark manifest")
    p_eval.add_argument("--predictions", type=Path, required=True)
    p_eval.add_argument("--benchmark-manifest", type=Path, required=True)
    p_eval.add_argument("--split", choices=("dev", "test"), default="test")
    p_eval.add_argument("--baseline-name", default="system")
    p_eval.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            manifest = build_benchmark_manifest(args.data_dir)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote frozen benchmark manifest: {args.out}")
        elif args.command == "identity":
            summary = run_identity_baseline(args.data_dir, output_dir=args.out, split=args.split)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.command == "evaluate":
            summary = evaluate_predictions_file(
                args.predictions,
                args.benchmark_manifest,
                output_path=args.out,
                split=args.split,
                baseline_name=args.baseline_name,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    except BenchmarkProtocolError as exc:
        print(f"Benchmark protocol error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
