"""Frozen benchmark protocol, strict validation, and deterministic Identity Baseline runner (Issue #11)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .audit import AUDIT_POLICY_VERSION, PASS_STATUSES, load_split_rows, sha256_file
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
    "Changing parent_manifest_sha256, dev_sha256, or test_sha256 invalidates benchmark results.",
    "Changing metric spec_version, rounding, tokenizer rule, or preservation taxonomy invalidates prior summaries.",
    "Changing system_instruction_sha256, base_model revision, or locked generation_params requires re-running all baselines under the new protocol.",
    "Tuning prompts, hyperparameters, or checkpoint selection on held-out test predictions invalidates held-out status.",
]


class BenchmarkProtocolError(ValueError):
    """Benchmark data manifest, split hash, predictions, or protocol contract failed verification."""


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def _sha256_canonical(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _write_exclusive_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def _expected_split_count(manifest: dict[str, Any], split: str) -> int | None:
    counts = manifest.get("split_counts")
    if isinstance(counts, dict) and isinstance(counts.get(split), dict):
        entry = counts[split]
        for key in ("after_subset", "after_l4_filter", "prepared", "rows"):
            val = entry.get(key)
            if type(val) is int and val >= 0:
                return val
    return None


def _current_system_instruction_sha256() -> str:
    return hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()


def validate_benchmark_manifest_contract(benchmark_manifest: Any) -> None:
    """Reject benchmark manifests incompatible with the active protocol, prompt, model, or metrics."""
    if not isinstance(benchmark_manifest, dict):
        raise BenchmarkProtocolError("Benchmark manifest must be a JSON object.")
    if benchmark_manifest.get("schema_version") != BENCHMARK_PROTOCOL_SCHEMA_VERSION:
        raise BenchmarkProtocolError(
            f"Unsupported benchmark schema_version: {benchmark_manifest.get('schema_version')!r}"
        )
    if benchmark_manifest.get("protocol_version") != BENCHMARK_PROTOCOL_VERSION:
        raise BenchmarkProtocolError(
            f"Incompatible protocol_version: {benchmark_manifest.get('protocol_version')!r} "
            f"(expected {BENCHMARK_PROTOCOL_VERSION!r})"
        )

    dm = benchmark_manifest.get("data_manifest")
    if not isinstance(dm, dict):
        raise BenchmarkProtocolError("Benchmark manifest missing data_manifest metadata.")
    if dm.get("audit_policy_version") != AUDIT_POLICY_VERSION:
        raise BenchmarkProtocolError(
            f"Incompatible audit_policy_version: {dm.get('audit_policy_version')!r}"
        )
    if dm.get("audit_status") not in PASS_STATUSES:
        raise BenchmarkProtocolError(
            f"Benchmark data manifest audit_status must be PASS/PASS_WITH_WARNINGS, got {dm.get('audit_status')!r}"
        )

    if benchmark_manifest.get("split_governance") != SPLIT_GOVERNANCE:
        raise BenchmarkProtocolError("Benchmark split_governance does not match locked policy.")
    if benchmark_manifest.get("base_model") != LOCKED_BASE_MODEL:
        raise BenchmarkProtocolError("Benchmark base_model does not match locked model revision.")

    prompt_contract = benchmark_manifest.get("prompt_contract")
    if (
        not isinstance(prompt_contract, dict)
        or prompt_contract.get("system_instruction_sha256") != _current_system_instruction_sha256()
    ):
        raise BenchmarkProtocolError(
            "Benchmark prompt_contract system_instruction_sha256 mismatch."
        )

    if benchmark_manifest.get("generation_params") != LOCKED_GENERATION_PARAMS:
        raise BenchmarkProtocolError("Benchmark generation_params do not match locked contract.")
    if benchmark_manifest.get("metric_spec") != LOCKED_METRIC_SPEC:
        raise BenchmarkProtocolError("Benchmark metric_spec does not match active evaluator.")

    splits = benchmark_manifest.get("splits")
    if not isinstance(splits, dict):
        raise BenchmarkProtocolError("Benchmark manifest missing splits metadata.")
    for sp in ("dev", "test"):
        meta = splits.get(sp)
        if (
            not isinstance(meta, dict)
            or not isinstance(meta.get("sha256"), str)
            or len(meta["sha256"]) != 64
            or type(meta.get("count")) is not int
            or meta["count"] < 1
        ):
            raise BenchmarkProtocolError(f"Benchmark manifest invalid split metadata for {sp!r}.")


def build_benchmark_manifest(
    data_dir: Path,
    *,
    manifest_path: Path | None = None,
    train_path: Path | None = None,
    dev_path: Path | None = None,
    test_path: Path | None = None,
) -> dict[str, Any]:
    """Verify audited train/dev/test files and construct a deterministic benchmark manifest."""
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
        raise BenchmarkProtocolError("Held-out test.jsonl SHA-256 mismatch against data manifest.")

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
    data_manifest_sha = sha256_file(resolved_manifest)
    parent_info = manifest.get("parent_manifest")
    parent_sha = (
        parent_info.get("manifest_sha256")
        if isinstance(parent_info, dict) and isinstance(parent_info.get("manifest_sha256"), str)
        else data_manifest_sha
    )

    payload = {
        "schema_version": BENCHMARK_PROTOCOL_SCHEMA_VERSION,
        "protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "data_manifest": {
            "path": resolved_manifest.name,
            "sha256": data_manifest_sha,
            "parent_manifest_sha256": parent_sha,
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
            "system_instruction_sha256": _current_system_instruction_sha256(),
        },
        "base_model": LOCKED_BASE_MODEL,
        "generation_params": LOCKED_GENERATION_PARAMS,
        "metric_spec": LOCKED_METRIC_SPEC,
        "invalidation_rules": INVALIDATION_RULES,
    }
    validate_benchmark_manifest_contract(payload)
    return payload


def freeze_benchmark_manifest(
    data_dir: Path,
    *,
    out_path: Path,
    manifest_path: Path | None = None,
    train_path: Path | None = None,
    dev_path: Path | None = None,
    test_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze and exclusively write benchmark_manifest.json without overwriting prior freezes."""
    payload = build_benchmark_manifest(
        data_dir,
        manifest_path=manifest_path,
        train_path=train_path,
        dev_path=dev_path,
        test_path=test_path,
    )
    _write_exclusive_bytes(out_path, _canonical_json_bytes(payload))
    return payload


def validate_predictions_against_split(
    pred_rows: list[Any],
    ref_rows: list[dict[str, str]],
    *,
    split: str,
) -> list[dict[str, str]]:
    """Verify exact 1-to-1 ID bijection, non-duplication, schema types, and reference original/normalized."""
    if not isinstance(pred_rows, list) or not pred_rows:
        raise BenchmarkProtocolError("Predictions must be a non-empty list.")
    if not ref_rows:
        raise BenchmarkProtocolError(f"Reference split {split!r} is empty.")

    expected_by_id: dict[str, dict[str, str]] = {
        f"{split}-{idx:05d}": row for idx, row in enumerate(ref_rows)
    }
    seen_by_id: dict[str, dict[str, str]] = {}

    for line_idx, row in enumerate(pred_rows):
        if not isinstance(row, dict):
            raise BenchmarkProtocolError(f"Prediction row {line_idx} must be a JSON object.")
        for key in ("id", "original", "normalized", "prediction"):
            if key not in row or type(row[key]) is not str:
                raise BenchmarkProtocolError(
                    f"Prediction row {line_idx} missing required string field {key!r}."
                )
        row_id = row["id"]
        if row_id in seen_by_id:
            raise BenchmarkProtocolError(f"Duplicate prediction id {row_id!r} at row {line_idx}.")
        if row_id not in expected_by_id:
            raise BenchmarkProtocolError(
                f"Unexpected prediction id {row_id!r} outside locked {split} split."
            )
        ref = expected_by_id[row_id]
        if row["original"] != ref["original"]:
            raise BenchmarkProtocolError(
                f"Prediction id {row_id!r} original text mismatches locked reference split."
            )
        if row["normalized"] != ref["normalized"]:
            raise BenchmarkProtocolError(
                f"Prediction id {row_id!r} normalized text mismatches locked reference split."
            )
        seen_by_id[row_id] = {
            "id": row_id,
            "original": row["original"],
            "normalized": row["normalized"],
            "prediction": row["prediction"],
        }

    missing_ids = sorted(set(expected_by_id) - set(seen_by_id))
    if missing_ids:
        raise BenchmarkProtocolError(
            f"Missing {len(missing_ids)} prediction id(s) from locked {split} split (first: {missing_ids[0]!r})."
        )

    return [seen_by_id[f"{split}-{idx:05d}"] for idx in range(len(ref_rows))]


def _load_and_verify_frozen_manifest(benchmark_manifest_path: Path) -> dict[str, Any]:
    if not benchmark_manifest_path.is_file():
        raise BenchmarkProtocolError(
            f"Frozen benchmark manifest not found: {benchmark_manifest_path}"
        )
    try:
        bm = json.loads(benchmark_manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise BenchmarkProtocolError(
            f"Benchmark manifest is unreadable or invalid JSON: {benchmark_manifest_path}"
        ) from None
    validate_benchmark_manifest_contract(bm)
    return bm


def _load_and_verify_reference_split(
    split_path: Path,
    benchmark_manifest: dict[str, Any],
    *,
    split: str,
) -> list[dict[str, str]]:
    if not split_path.is_file():
        raise BenchmarkProtocolError(f"Reference split file not found: {split_path}")
    expected_meta = benchmark_manifest["splits"][split]
    actual_sha = sha256_file(split_path)
    if actual_sha != expected_meta["sha256"]:
        raise BenchmarkProtocolError(
            f"Reference {split} split SHA-256 mismatch against frozen benchmark manifest."
        )
    ref_rows = load_split_rows(split_path)
    if len(ref_rows) != expected_meta["count"]:
        raise BenchmarkProtocolError(
            f"Reference {split} count ({len(ref_rows)}) mismatches frozen manifest ({expected_meta['count']})."
        )
    return ref_rows


def evaluate_against_protocol(
    pred_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, str]],
    benchmark_manifest: dict[str, Any],
    *,
    split: str,
    predictions_sha256: str,
    baseline_name: str = "system",
) -> dict[str, Any]:
    """Validate predictions against reference split & contract, then compute deterministic summary."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Unsupported evaluation split: {split!r}")
    validate_benchmark_manifest_contract(benchmark_manifest)
    canonical_rows = validate_predictions_against_split(pred_rows, ref_rows, split=split)

    split_meta = benchmark_manifest["splits"][split]
    basic = summarize(canonical_rows)
    err = evaluate_normalization(
        canonical_rows,
        correction_events=True,
        limits=DEFAULT_LIMITS,
        on_limit="status",
    )
    if baseline_name == "identity" and err.get("d_baseline", 0) > 0 and err.get("err") != 0.0:
        raise BenchmarkProtocolError(
            f"Identity baseline invariant violated: expected ERR=0.0 when D_b>0, got {err.get('err')}"
        )
    preservation = evaluate_preservation(canonical_rows)

    return {
        "schema_version": BENCHMARK_PROTOCOL_SCHEMA_VERSION,
        "protocol_version": benchmark_manifest["protocol_version"],
        "baseline_name": baseline_name,
        "benchmark_manifest_sha256": _sha256_canonical(benchmark_manifest),
        "data_manifest_sha256": benchmark_manifest["data_manifest"]["sha256"],
        "parent_manifest_sha256": benchmark_manifest["data_manifest"].get("parent_manifest_sha256"),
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
    benchmark_manifest_path: Path,
    output_dir: Path,
    split: str = "test",
    split_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic CPU identity baseline using a pre-frozen benchmark manifest without overwriting."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(
            f"Identity baseline split must be 'dev' or 'test', got {split!r}"
        )

    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    resolved_split = split_path or (data_dir / f"{split}.jsonl")
    ref_rows = _load_and_verify_reference_split(resolved_split, benchmark_manifest, split=split)

    predictions_out = output_dir / "identity_predictions.jsonl"
    summary_out = output_dir / "identity_summary.json"
    if predictions_out.exists() or summary_out.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing identity baseline artifacts in {output_dir}"
        )

    pred_rows: list[dict[str, str]] = [
        {
            "id": f"{split}-{idx:05d}",
            "original": r["original"],
            "normalized": r["normalized"],
            "prediction": identity_baseline(r["original"]),
        }
        for idx, r in enumerate(ref_rows)
    ]

    pred_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pred_rows).encode(
        "utf-8"
    )
    _write_exclusive_bytes(predictions_out, pred_bytes)
    preds_sha = sha256_file(predictions_out)

    summary = evaluate_against_protocol(
        pred_rows,
        ref_rows,
        benchmark_manifest,
        split=split,
        predictions_sha256=preds_sha,
        baseline_name="identity",
    )
    _write_exclusive_bytes(summary_out, _canonical_json_bytes(summary))
    return summary


def evaluate_predictions_file(
    predictions_path: Path,
    benchmark_manifest_path: Path,
    *,
    reference_split_path: Path,
    output_path: Path | None = None,
    split: str = "test",
    baseline_name: str = "system",
) -> dict[str, Any]:
    """Evaluate a predictions JSONL file against a frozen benchmark manifest and verified split."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Unsupported evaluation split: {split!r}")
    if not predictions_path.is_file():
        raise BenchmarkProtocolError(f"Predictions file not found: {predictions_path}")

    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    ref_rows = _load_and_verify_reference_split(
        reference_split_path, benchmark_manifest, split=split
    )

    rows: list[Any] = []
    with predictions_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    summary = evaluate_against_protocol(
        rows,
        ref_rows,
        benchmark_manifest,
        split=split,
        predictions_sha256=sha256_file(predictions_path),
        baseline_name=baseline_name,
    )
    if output_path is not None:
        _write_exclusive_bytes(output_path, _canonical_json_bytes(summary))
    return summary
