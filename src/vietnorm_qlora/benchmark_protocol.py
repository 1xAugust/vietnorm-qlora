"""Frozen benchmark protocol, validation, and deterministic Identity Baseline runner (Issue #11)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .audit import load_split_rows, sha256_file
from .err_metrics import DEFAULT_LIMITS, METHOD, SPEC_VERSION, evaluate_normalization
from .evaluation import identity_baseline, summarize
from .prompt import SYSTEM_INSTRUCTION
from .semantic_preservation import (
    PRESERVATION_SCHEMA_VERSION,
    TAXONOMY_VERSION,
    evaluate_preservation,
)
from .training_gate import TrainingDataError, check_training_data

BENCHMARK_PROTOCOL_SCHEMA_VERSION = "1"
BENCHMARK_PROTOCOL_VERSION = "v1-l4"

LOCKED_BASE_MODEL: dict[str, str] = {
    "identifier": "Qwen/Qwen2.5-1.5B-Instruct",
    "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

LOCKED_GENERATION_PARAMS: dict[str, Any] = {
    "do_sample": False,
    "temperature": None,
    "top_p": None,
    "num_beams": 1,
    "max_new_tokens": 256,
    "repetition_penalty": 1.0,
    "stop_policy": "eos_or_max_new_tokens",
}

LOCKED_METRIC_SPEC: dict[str, Any] = {
    "basic_metrics": {
        "names": ["exact_match", "cer", "change_rate"],
        "rounding_decimals": 6,
    },
    "err_metrics": {
        "spec_version": SPEC_VERSION,
        "method": METHOD,
        "paper_compatible": False,
        "rounding_decimals": 6,
        "correction_events": True,
        "max_table_cells": DEFAULT_LIMITS.max_table_cells,
        "max_states": DEFAULT_LIMITS.max_states,
        "on_limit": "status",
    },
    "preservation_metrics": {
        "schema_version": PRESERVATION_SCHEMA_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
    },
}

SPLIT_GOVERNANCE: dict[str, Any] = {
    "dev_role": "prompt_and_checkpoint_selection",
    "test_role": "held_out_final_evaluation_only",
    "forbid_test_tuning": True,
}

INVALIDATION_RULES: list[str] = [
    "Changing benchmark_protocol_version invalidates cross-run table comparisons.",
    "Changing data_manifest_sha256, dev_sha256, or test_sha256 invalidates benchmark results.",
    "Changing metric spec_version, rounding, tokenizer rule, or preservation taxonomy invalidates prior summaries.",
    "Changing system_instruction_sha256, base_model revision, or locked generation_params requires re-running all baselines under the new protocol.",
    "Tuning prompts, hyperparameters, or checkpoint selection on held-out test predictions invalidates held-out status.",
]


class BenchmarkProtocolError(ValueError):
    """Benchmark data manifest, split hash, or protocol contract failed verification."""


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256_canonical(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _expected_split_count(manifest: dict[str, Any], split: str) -> int | None:
    counts = manifest.get("split_counts")
    if isinstance(counts, dict) and isinstance(counts.get(split), dict):
        entry = counts[split]
        for key in ("after_subset", "after_l4_filter", "prepared", "rows"):
            val = entry.get(key)
            if type(val) is int and val >= 0:
                return val
    return None


def build_benchmark_manifest(
    data_dir: Path,
    *,
    manifest_path: Path | None = None,
    train_path: Path | None = None,
    dev_path: Path | None = None,
    test_path: Path | None = None,
) -> dict[str, Any]:
    """Verify audited train/dev/test files and freeze a deterministic benchmark manifest."""
    resolved_train = train_path or (data_dir / "train.jsonl")
    resolved_dev = dev_path or (data_dir / "dev.jsonl")
    resolved_test = test_path or (data_dir / "test.jsonl")
    resolved_manifest = manifest_path or (data_dir / "manifest.json")

    try:
        check_training_data(resolved_train, resolved_dev, resolved_manifest)
    except TrainingDataError as exc:
        raise BenchmarkProtocolError(f"Training/dev audit gate failed: {exc}") from None

    if not resolved_test.is_file():
        raise BenchmarkProtocolError(f"Held-out test split not found: {resolved_test}")

    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    prepared_hashes = manifest.get("prepared_split_sha256")
    if not isinstance(prepared_hashes, dict) or not isinstance(prepared_hashes.get("test"), str):
        raise BenchmarkProtocolError("Data manifest missing prepared_split_sha256['test'].")

    actual_test_sha = sha256_file(resolved_test)
    if actual_test_sha != prepared_hashes["test"]:
        raise BenchmarkProtocolError(
            "Held-out test.jsonl SHA-256 mismatch against data manifest."
        )

    dev_rows = load_split_rows(resolved_dev)
    test_rows = load_split_rows(resolved_test)
    if not dev_rows or not test_rows:
        raise BenchmarkProtocolError("Dev and test splits must both be non-empty.")

    exp_dev = _expected_split_count(manifest, "dev")
    exp_test = _expected_split_count(manifest, "test")
    if exp_dev is not None and len(dev_rows) != exp_dev:
        raise BenchmarkProtocolError(
            f"Dev row count ({len(dev_rows)}) mismatches manifest ({exp_dev})."
        )
    if exp_test is not None and len(test_rows) != exp_test:
        raise BenchmarkProtocolError(
            f"Test row count ({len(test_rows)}) mismatches manifest ({exp_test})."
        )

    audit = manifest.get("data_leakage_audit", {})
    source = manifest.get("source", {}) if isinstance(manifest.get("source"), dict) else {}
    dataset_identifier = manifest.get("dataset_identifier") or source.get("dataset_identifier")
    dataset_revision = manifest.get("resolved_revision") or source.get("resolved_revision")
    return {
        "schema_version": BENCHMARK_PROTOCOL_SCHEMA_VERSION,
        "protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "data_manifest": {
            "path": resolved_manifest.name,
            "sha256": sha256_file(resolved_manifest),
            "dataset_identifier": dataset_identifier,
            "dataset_revision": dataset_revision,
            "audit_policy_version": audit.get("audit_policy_version"),
            "audit_status": audit.get("status"),
            "audit_warnings": audit.get("warnings", []),
        },
        "splits": {
            "dev": {
                "filename": resolved_dev.name,
                "sha256": prepared_hashes["dev"],
                "count": len(dev_rows),
            },
            "test": {
                "filename": resolved_test.name,
                "sha256": actual_test_sha,
                "count": len(test_rows),
            },
        },
        "split_governance": SPLIT_GOVERNANCE,
        "prompt_contract": {
            "system_instruction_sha256": hashlib.sha256(
                SYSTEM_INSTRUCTION.encode("utf-8")
            ).hexdigest(),
        },
        "base_model": LOCKED_BASE_MODEL,
        "generation_params": LOCKED_GENERATION_PARAMS,
        "metric_spec": LOCKED_METRIC_SPEC,
        "invalidation_rules": INVALIDATION_RULES,
    }


def evaluate_against_protocol(
    rows: list[dict[str, Any]],
    benchmark_manifest: dict[str, Any],
    *,
    split: str,
    predictions_sha256: str,
    baseline_name: str = "system",
) -> dict[str, Any]:
    """Compute locked basic, ERR, and preservation summaries without echoing raw rows."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Unsupported evaluation split: {split!r}")
    split_meta = benchmark_manifest["splits"][split]
    if len(rows) != split_meta["count"]:
        raise BenchmarkProtocolError(
            f"Prediction count ({len(rows)}) != locked {split} count ({split_meta['count']})."
        )

    basic = summarize(rows)
    err = evaluate_normalization(
        rows,
        correction_events=True,
        limits=DEFAULT_LIMITS,
        on_limit="status",
    )
    if baseline_name == "identity" and err.get("d_baseline", 0) > 0 and err.get("err") != 0.0:
        raise BenchmarkProtocolError(
            f"Identity baseline invariant violated: expected ERR=0.0 when D_b>0, got {err.get('err')}"
        )
    preservation = evaluate_preservation(rows)

    return {
        "schema_version": BENCHMARK_PROTOCOL_SCHEMA_VERSION,
        "protocol_version": benchmark_manifest["protocol_version"],
        "baseline_name": baseline_name,
        "benchmark_manifest_sha256": _sha256_canonical(benchmark_manifest),
        "data_manifest_sha256": benchmark_manifest["data_manifest"]["sha256"],
        "split": split,
        "split_sha256": split_meta["sha256"],
        "count": basic["count"],
        "forbid_test_tuning": True,
        "metric_versions": {
            "basic_rounding_decimals": LOCKED_METRIC_SPEC["basic_metrics"]["rounding_decimals"],
            "err_spec_version": SPEC_VERSION,
            "err_method": METHOD,
            "paper_compatible": False,
            "preservation_schema_version": PRESERVATION_SCHEMA_VERSION,
            "preservation_taxonomy_version": TAXONOMY_VERSION,
        },
        "generation_params": benchmark_manifest["generation_params"],
        "predictions_sha256": predictions_sha256,
        "basic_metrics": basic,
        "err_metrics": err,
        "preservation_report": preservation,
    }


def run_identity_baseline(
    data_dir: Path,
    *,
    output_dir: Path,
    split: str = "test",
    manifest_path: Path | None = None,
    train_path: Path | None = None,
    dev_path: Path | None = None,
    test_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze benchmark manifest, run deterministic identity baseline on CPU, and persist summary."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Identity baseline split must be 'dev' or 'test', got {split!r}")

    benchmark_manifest = build_benchmark_manifest(
        data_dir,
        manifest_path=manifest_path,
        train_path=train_path,
        dev_path=dev_path,
        test_path=test_path,
    )
    split_file = (
        (test_path or (data_dir / "test.jsonl"))
        if split == "test"
        else (dev_path or (data_dir / "dev.jsonl"))
    )
    src_rows = load_split_rows(split_file)
    pred_rows: list[dict[str, str]] = [
        {
            "id": f"{split}-{idx:05d}",
            "original": r["original"],
            "normalized": r["normalized"],
            "prediction": identity_baseline(r["original"]),
        }
        for idx, r in enumerate(src_rows)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = output_dir / "benchmark_manifest.json"
    predictions_out = output_dir / "identity_predictions.jsonl"
    summary_out = output_dir / "identity_summary.json"

    manifest_out.write_bytes(_canonical_json_bytes(benchmark_manifest))
    with predictions_out.open("w", encoding="utf-8", newline="\n") as f:
        for row in pred_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    preds_sha = sha256_file(predictions_out)
    summary = evaluate_against_protocol(
        pred_rows,
        benchmark_manifest,
        split=split,
        predictions_sha256=preds_sha,
        baseline_name="identity",
    )
    summary_out.write_bytes(_canonical_json_bytes(summary))
    return summary


def evaluate_predictions_file(
    predictions_path: Path,
    benchmark_manifest_path: Path,
    *,
    output_path: Path | None = None,
    split: str = "test",
    baseline_name: str = "system",
) -> dict[str, Any]:
    """Evaluate a saved predictions JSONL file against a frozen benchmark_manifest.json."""
    if not predictions_path.is_file():
        raise BenchmarkProtocolError(f"Predictions file not found: {predictions_path}")
    if not benchmark_manifest_path.is_file():
        raise BenchmarkProtocolError(f"Benchmark manifest not found: {benchmark_manifest_path}")

    benchmark_manifest = json.loads(benchmark_manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    with predictions_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    summary = evaluate_against_protocol(
        rows,
        benchmark_manifest,
        split=split,
        predictions_sha256=sha256_file(predictions_path),
        baseline_name=baseline_name,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(_canonical_json_bytes(summary))
    return summary
