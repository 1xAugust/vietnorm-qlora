"""CLI entry point for controlled QLoRA 1k/3k/5k adapter evaluation (Issue #15)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.adapter_evaluator import (
    SUPPORTED_SUBSET_SIZES,
    evaluate_qlora_adapter,
    recompute_adapter_evaluation_from_predictions,
)
from vietnorm_qlora.benchmark_protocol import BenchmarkProtocolError
from vietnorm_qlora.inference import SUPPORTED_PRECISIONS


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Evaluate a locked QLoRA adapter (1k/3k/5k) under the v1-l4 benchmark protocol"
    )
    p.add_argument("--benchmark-manifest", type=Path, required=True)
    p.add_argument("--reference-split", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--subset-size", type=int, choices=SUPPORTED_SUBSET_SIZES, required=True)
    p.add_argument(
        "--adapter-dir", type=Path, help="Directory holding selected adapter_model.safetensors"
    )
    p.add_argument(
        "--adapter-registry", type=Path, help="Optional locked selected_adapters_1k_3k_5k.json"
    )
    p.add_argument(
        "--expected-adapter-sha256", help="Optional expected SHA-256 of adapter_model.safetensors"
    )
    p.add_argument(
        "--compare-predictions",
        type=Path,
        help="Optional baseline predictions JSONL for vs-baseline counts",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Output directory for predictions, manifest, summary and error buckets",
    )
    p.add_argument("--run-id", help="Optional explicit run_id")
    p.add_argument("--precision", choices=SUPPORTED_PRECISIONS, default="nf4")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--recompute-from-predictions",
        type=Path,
        help="CPU-only mode: recompute summary and error buckets from an existing predictions JSONL",
    )

    args = p.parse_args(argv)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        if args.recompute_from_predictions is not None:
            result = recompute_adapter_evaluation_from_predictions(
                benchmark_manifest_path=args.benchmark_manifest,
                reference_split_path=args.reference_split,
                predictions_path=args.recompute_from_predictions,
                subset_size=args.subset_size,
                split=args.split,
                compare_predictions_path=args.compare_predictions,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.adapter_dir is None or args.out is None:
            p.error(
                "--adapter-dir and --out are required unless --recompute-from-predictions is used."
            )

        summary = evaluate_qlora_adapter(
            benchmark_manifest_path=args.benchmark_manifest,
            reference_split_path=args.reference_split,
            adapter_dir=args.adapter_dir,
            output_dir=args.out,
            subset_size=args.subset_size,
            split=args.split,
            precision=args.precision,
            batch_size=args.batch_size,
            resume=args.resume,
            run_id=args.run_id,
            registry_path=args.adapter_registry,
            expected_adapter_sha256=args.expected_adapter_sha256,
            compare_predictions_path=args.compare_predictions,
            repo_root=Path(__file__).resolve().parents[1],
            command_argv=raw_argv,
        )
    except (BenchmarkProtocolError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Adapter evaluator error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
