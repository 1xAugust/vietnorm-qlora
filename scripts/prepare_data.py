"""Prepare ViLexNorm SFT splits and optional nested subsets.

Supports the official split CSVs from ``ngxtnhi/ViLexNorm`` (GitHub or ``--csv-dir``)
using only the Python standard library, as well as Hugging Face ``datasets`` inputs
with a ``type`` column via ``--source hf``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vietnorm_qlora.prompt import SYSTEM_INSTRUCTION

INSTRUCTION = SYSTEM_INSTRUCTION
OFFICIAL_DATASET_ID = "ngxtnhi/ViLexNorm"
OFFICIAL_REVISION = "1070c6b9b00830fad278f48d9797df9ae1c942ac"
OFFICIAL_URL_TEMPLATE = "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/{revision}/data/{split}.csv"
OFFICIAL_CSV_SHA256 = {
    "train": "616757088b9103d6f39ea2f790e9469bde5c39f13cfcf0f676aaf840916fc8b1",
    "dev": "c19c8334b903852ae0c549116a518ca8430a39b3042b6292a32b664dedd020d2",
    "test": "a631e9a346e9de6144d87e6388b3a037830b63adf176d2ade187381f07df85bb",
}
REQUIRED_HF_COLUMNS = frozenset({"original", "normalized", "type"})
REQUIRED_CSV_COLUMNS = frozenset({"original", "normalized"})
SPLIT_NAMES = ("train", "dev", "test")
_FULL_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")


def format_example(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": row["original"]},
        ],
        "completion": [{"role": "assistant", "content": row["normalized"]}],
    }


def _resolved_revision(dataset: object, requested_revision: str | None) -> str | None:
    for source in (dataset, getattr(dataset, "info", None)):
        if source is None:
            continue
        for attribute in ("resolved_revision", "dataset_revision", "revision", "_revision"):
            value = getattr(source, attribute, None)
            if isinstance(value, str) and value:
                return value
    if requested_revision and _FULL_SHA_RE.fullmatch(requested_revision):
        return requested_revision
    return None


def _validate_subset_sizes(sizes: Sequence[int]) -> list[int]:
    validated = list(sizes)
    for size in validated:
        if size <= 0:
            raise ValueError(f"--subset-sizes values must be positive integers, got {size}")
    for prev, curr in zip(validated, validated[1:]):
        if curr <= prev:
            raise ValueError(
                f"--subset-sizes must be strictly increasing, got {prev} followed by {curr}"
            )
    return validated


def _parse_csv_bytes(
    raw_bytes: bytes, split_name: str
) -> tuple[list[dict[str, str]], list[str]]:
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fieldnames = list(reader.fieldnames or [])
    missing = REQUIRED_CSV_COLUMNS.difference(fieldnames)
    if missing:
        raise ValueError(
            f"{split_name}.csv is missing required columns: {', '.join(sorted(missing))}"
        )
    rows = [
        {"original": row["original"], "normalized": row["normalized"]}
        for row in reader
    ]
    return rows, fieldnames


def _load_official_local_csv(
    csv_dir: Path,
    *,
    dataset_id: str,
    revision: str | None = None,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    import hashlib

    splits: dict[str, list[dict[str, str]]] = {}
    source_csv_sha256: dict[str, str] = {}
    input_schema: list[str] = []
    for name in SPLIT_NAMES:
        csv_path = csv_dir / f"{name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Expected split CSV not found: {csv_path}")
        raw_bytes = csv_path.read_bytes()
        source_csv_sha256[name] = hashlib.sha256(raw_bytes).hexdigest()
        rows, fieldnames = _parse_csv_bytes(raw_bytes, name)
        splits[name] = rows
        if not input_schema:
            input_schema = fieldnames

    mismatches = [
        name
        for name in SPLIT_NAMES
        if source_csv_sha256[name] != OFFICIAL_CSV_SHA256[name]
    ]
    matches_official = not mismatches

    if revision is not None:
        normalized_rev = revision.strip().lower()
        if normalized_rev != OFFICIAL_REVISION:
            raise ValueError(
                f"Local CSV source cannot claim unverified commit revision {revision!r}; "
                f"only official revision {OFFICIAL_REVISION!r} with matching SHA-256 checksums "
                "is verifiable locally. Omit --revision and set a custom --dataset for local CSVs."
            )
        if not matches_official:
            detail = ", ".join(
                f"{name}.csv={source_csv_sha256[name]} (expected {OFFICIAL_CSV_SHA256[name]})"
                for name in mismatches
            )
            raise ValueError(
                f"Local CSV SHA-256 mismatch for official revision {OFFICIAL_REVISION}: {detail}."
            )
        if dataset_id != OFFICIAL_DATASET_ID:
            raise ValueError(
                f"Official revision {OFFICIAL_REVISION} requires --dataset {OFFICIAL_DATASET_ID!r}, "
                f"got {dataset_id!r}."
            )
        resolved_revision: str | None = OFFICIAL_REVISION
        provenance = {
            "mode": "local-csv-official-verified",
            "verified_official_csv_sha256": True,
        }
    elif matches_official and dataset_id == OFFICIAL_DATASET_ID:
        resolved_revision = OFFICIAL_REVISION
        provenance = {
            "mode": "local-csv-official-verified",
            "verified_official_csv_sha256": True,
        }
    else:
        if dataset_id == OFFICIAL_DATASET_ID:
            raise ValueError(
                f"Local CSV SHA-256 does not match official {OFFICIAL_DATASET_ID} "
                f"({OFFICIAL_REVISION}); use a custom --dataset identifier (without official "
                "--revision) for custom or fixture CSVs."
            )
        resolved_revision = None
        provenance = {
            "mode": "local-csv-custom",
            "verified_official_csv_sha256": False,
        }

    meta = {
        "source_mode": provenance["mode"],
        "source_provenance": provenance,
        "resolved_revision": resolved_revision,
        "fingerprint": None,
        "input_schema": input_schema,
        "unique_type_values": list(SPLIT_NAMES),
        "source_csv_sha256": source_csv_sha256,
    }
    return splits, meta


def _load_official_github_csv(
    revision: str,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    import hashlib

    if not _FULL_SHA_RE.fullmatch(revision):
        raise ValueError(
            f"--revision for {OFFICIAL_DATASET_ID} must be a full 40-character commit SHA "
            f"(recommended: {OFFICIAL_REVISION}), got {revision!r}"
        )
    splits: dict[str, list[dict[str, str]]] = {}
    source_csv_sha256: dict[str, str] = {}
    input_schema: list[str] = []
    normalized_rev = revision.lower()
    for name in SPLIT_NAMES:
        url = OFFICIAL_URL_TEMPLATE.format(revision=normalized_rev, split=name)
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw_bytes = resp.read()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        expected = OFFICIAL_CSV_SHA256.get(name) if normalized_rev == OFFICIAL_REVISION else None
        if expected is not None and digest != expected:
            raise ValueError(
                f"Downloaded {name}.csv SHA-256 ({digest}) does not match expected {expected}"
            )
        source_csv_sha256[name] = digest
        rows, fieldnames = _parse_csv_bytes(raw_bytes, name)
        splits[name] = rows
        if not input_schema:
            input_schema = fieldnames
    meta = {
        "source_mode": "ngxtnhi-github",
        "resolved_revision": normalized_rev,
        "fingerprint": None,
        "input_schema": input_schema,
        "unique_type_values": list(SPLIT_NAMES),
        "source_csv_sha256": source_csv_sha256,
    }
    return splits, meta


def _load_hf_dataset(
    dataset_id: str, revision: str | None
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    from datasets import load_dataset

    all_rows = load_dataset(dataset_id, split="train", revision=revision)
    missing_columns = REQUIRED_HF_COLUMNS.difference(all_rows.column_names)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        hint = (
            f" Note: upstream '{dataset_id}' lacks split column 'type'; "
            f"use '--dataset {OFFICIAL_DATASET_ID} --revision {OFFICIAL_REVISION}' or '--csv-dir'."
            if "type" in missing_columns
            else ""
        )
        raise ValueError(f"Dataset is missing required columns: {missing}.{hint}")

    unique_type_values = set(all_rows.unique("type"))
    permitted_type_values = set(SPLIT_NAMES)
    missing_types = permitted_type_values - unique_type_values
    unexpected_types = unique_type_values - permitted_type_values
    if missing_types or unexpected_types:
        details = []
        if missing_types:
            details.append(f"missing expected values: {', '.join(sorted(missing_types))}")
        if unexpected_types:
            values = ", ".join(sorted(repr(value) for value in unexpected_types))
            details.append(f"unexpected values: {values}")
        raise ValueError(
            "Dataset 'type' values must be exactly train, dev, test; " + "; ".join(details)
        )

    splits: dict[str, list[dict[str, str]]] = {}
    for value in SPLIT_NAMES:
        ds = all_rows.filter(lambda row: row["type"] == value)
        splits[value] = [{"original": r["original"], "normalized": r["normalized"]} for r in ds]

    meta = {
        "source_mode": "hf",
        "resolved_revision": _resolved_revision(all_rows, revision),
        "fingerprint": getattr(all_rows, "_fingerprint", None),
        "input_schema": list(all_rows.column_names),
        "unique_type_values": sorted(unique_type_values),
    }
    return splits, meta


def _write_jsonl_lf(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(format_example(row), ensure_ascii=False) + "\n")


def _write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=OFFICIAL_DATASET_ID)
    p.add_argument(
        "--source",
        choices=("auto", "ngxtnhi", "local-csv", "hf"),
        default="auto",
        help="Data source loader (default: auto-detect from --csv-dir or --dataset)",
    )
    p.add_argument("--csv-dir", type=Path, help="Local directory with train.csv, dev.csv, test.csv")
    p.add_argument("--revision", help="Dataset commit SHA or revision to pin")
    p.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--max-train", type=int, default=3000, help="0 means all training rows")
    p.add_argument(
        "--subset-sizes",
        type=int,
        nargs="+",
        help="Nested increasing train subset sizes (e.g. 1000 3000 5000)",
    )
    p.add_argument(
        "--filter-l4",
        action="store_true",
        help="Apply approved L4 deterministic train filtering before shuffling/subsetting",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--audit",
        action="store_true",
        help="Audit splits before subsetting; on FAIL write nothing and exit 1",
    )
    p.add_argument(
        "--allow-leakage",
        action="store_true",
        help="With --audit: write splits even on FAIL; the manifest still records FAIL",
    )
    p.add_argument(
        "--near-threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for Vietnamese near-duplicates (default: 0.85); "
        "training accepts at most 0.85",
    )
    args = p.parse_args(argv)

    if args.max_train < 0:
        p.error("--max-train must be nonnegative")
    if args.allow_leakage and not args.audit:
        p.error("--allow-leakage requires --audit")
    if args.subset_sizes is not None and not args.audit:
        p.error("--subset-sizes requires --audit")
    if args.subset_sizes is not None and args.allow_leakage:
        p.error("--subset-sizes cannot be used with --allow-leakage")

    subset_sizes: list[int] | None = None
    if args.subset_sizes is not None:
        try:
            subset_sizes = _validate_subset_sizes(args.subset_sizes)
        except ValueError as e:
            p.error(str(e))

    from vietnorm_qlora.audit import (
        HELD_OUT_SPLITS,
        NearDuplicateConfig,
        audit_splits,
        filter_train_split_l4,
        manifest_audit_entry,
        sha256_file,
        validate_threshold,
    )

    try:
        validate_threshold(args.near_threshold)
    except ValueError as e:
        p.error(str(e))

    source_mode = args.source
    if source_mode == "auto":
        if args.csv_dir is not None:
            source_mode = "local-csv"
        elif args.dataset == OFFICIAL_DATASET_ID:
            source_mode = "ngxtnhi"
        else:
            source_mode = "hf"

    if source_mode == "local-csv":
        if args.csv_dir is None:
            p.error("--source local-csv requires --csv-dir")
        raw_splits, source_meta = _load_official_local_csv(
            args.csv_dir, dataset_id=args.dataset, revision=args.revision
        )
    elif source_mode == "ngxtnhi":
        if not args.revision:
            p.error(f"--revision (full 40-char commit SHA, e.g. {OFFICIAL_REVISION}) is required")
        raw_splits, source_meta = _load_official_github_csv(args.revision)
    else:
        raw_splits, source_meta = _load_hf_dataset(args.dataset, args.revision)

    near_cfg = NearDuplicateConfig(threshold=args.near_threshold)
    filter_summary: dict[str, Any] | None = None
    if args.filter_l4:
        train_rows, filter_summary = filter_train_split_l4(
            raw_splits["train"], raw_splits["dev"], raw_splits["test"], config=near_cfg
        )
    else:
        train_rows = list(raw_splits["train"])

    if subset_sizes is not None and subset_sizes[-1] > len(train_rows):
        raise ValueError(
            f"Largest subset size ({subset_sizes[-1]}) exceeds available train rows ({len(train_rows)})"
        )

    shuffled_train = list(train_rows)
    random.Random(args.seed).shuffle(shuffled_train)

    if subset_sizes is not None:
        parent_train = shuffled_train
        parent_max_train = 0
    elif args.max_train:
        parent_train = shuffled_train[: args.max_train]
        parent_max_train = args.max_train
    else:
        parent_train = shuffled_train
        parent_max_train = 0

    parent_splits = {
        "train": parent_train,
        "dev": raw_splits["dev"],
        "test": raw_splits["test"],
    }
    parent_split_counts = {
        "train": {"before_subset": len(shuffled_train), "after_subset": len(parent_train)},
        "dev": {"before_subset": len(raw_splits["dev"]), "after_subset": len(raw_splits["dev"])},
        "test": {"before_subset": len(raw_splits["test"]), "after_subset": len(raw_splits["test"])},
    }

    parent_report = None
    if args.audit:
        parent_report = audit_splits(
            {"train": shuffled_train, "dev": raw_splits["dev"], "test": raw_splits["test"]},
            config=near_cfg,
        )
        if parent_report["has_leakage"]:
            totals = ", ".join(f"{k}={v}" for k, v in parent_report["collision_totals"].items())
            print(f"Audit FAIL: {totals}", file=sys.stderr)
            if not args.allow_leakage:
                print(
                    f"No file was written; files already in {args.output_dir} come from an "
                    "older run.",
                    file=sys.stderr,
                )
                return 1

    # Audit nested subsets before writing anything when --audit is set without --allow-leakage.
    subset_reports: dict[int, dict[str, Any]] = {}
    if args.audit and subset_sizes is not None:
        for size in subset_sizes:
            sub_report = audit_splits(
                {
                    "train": shuffled_train[:size],
                    "dev": raw_splits["dev"],
                    "test": raw_splits["test"],
                },
                config=near_cfg,
            )
            if sub_report["has_leakage"] and not args.allow_leakage:
                print(f"Subset {size} audit FAIL; aborting before writing.", file=sys.stderr)
                return 1
            subset_reports[size] = sub_report

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        path = args.output_dir / f"{name}.jsonl"
        _write_jsonl_lf(path, parent_splits[name])
        print(f"{name}: {len(parent_splits[name])} -> {path}")

    parent_sha256 = {name: sha256_file(args.output_dir / f"{name}.jsonl") for name in SPLIT_NAMES}
    parent_manifest: dict[str, Any] = {
        "dataset_identifier": args.dataset,
        "requested_revision": args.revision,
        "resolved_revision": source_meta["resolved_revision"],
        "fingerprint": source_meta["fingerprint"],
        "seed": args.seed,
        "max_train": parent_max_train,
        "input_schema": source_meta["input_schema"],
        "unique_type_values": source_meta["unique_type_values"],
        "split_counts": parent_split_counts,
        "prepared_split_sha256": {name: parent_sha256[name] for name in HELD_OUT_SPLITS},
    }
    if "source_provenance" in source_meta:
        parent_manifest["source_provenance"] = source_meta["source_provenance"]
    if "source_csv_sha256" in source_meta:
        parent_manifest["source_csv_sha256"] = source_meta["source_csv_sha256"]
    if subset_sizes is not None:
        parent_manifest["subset_sizes"] = subset_sizes
    if filter_summary is not None:
        parent_manifest["train_filtering"] = filter_summary
    if parent_report is not None:
        parent_manifest["data_leakage_audit"] = manifest_audit_entry(
            parent_report, "before_subset", parent_sha256
        )
        _write_json_lf(args.output_dir / "audit_report.json", parent_report)

    manifest_path = args.output_dir / "manifest.json"
    _write_json_lf(manifest_path, parent_manifest)

    if subset_sizes is not None:
        # Keep manifest.json immutable once hashed so child manifest_sha256 always matches disk bytes.
        parent_manifest_sha256 = sha256_file(manifest_path)
        dev_bytes = (args.output_dir / "dev.jsonl").read_bytes()
        test_bytes = (args.output_dir / "test.jsonl").read_bytes()
        subsets_meta: dict[str, dict[str, Any]] = {}
        for idx, size in enumerate(subset_sizes):
            sub_dir = args.output_dir / "subsets" / str(size)
            sub_dir.mkdir(parents=True, exist_ok=True)
            _write_jsonl_lf(sub_dir / "train.jsonl", shuffled_train[:size])
            (sub_dir / "dev.jsonl").write_bytes(dev_bytes)
            (sub_dir / "test.jsonl").write_bytes(test_bytes)
            sub_sha256 = {name: sha256_file(sub_dir / f"{name}.jsonl") for name in SPLIT_NAMES}
            sub_report = subset_reports[size]
            if sub_report["has_leakage"]:
                raise ValueError(f"Refusing to emit failed subset {size}")
            sub_manifest: dict[str, Any] = {
                "dataset_identifier": args.dataset,
                "requested_revision": args.revision,
                "resolved_revision": source_meta["resolved_revision"],
                "fingerprint": source_meta["fingerprint"],
                "seed": args.seed,
                "max_train": size,
                "input_schema": source_meta["input_schema"],
                "unique_type_values": source_meta["unique_type_values"],
                "split_counts": {
                    "train": {"before_subset": len(shuffled_train), "after_subset": size},
                    "dev": parent_split_counts["dev"],
                    "test": parent_split_counts["test"],
                },
                "prepared_split_sha256": {name: parent_sha256[name] for name in HELD_OUT_SPLITS},
                "parent_manifest": {
                    "manifest_file": "../../manifest.json",
                    "manifest_sha256": parent_manifest_sha256,
                    "split_counts": parent_split_counts,
                },
                "subset_info": {
                    "size": size,
                    "all_subset_sizes": subset_sizes,
                    "contains_subset": subset_sizes[idx - 1] if idx > 0 else None,
                    "contained_in_subset": (
                        subset_sizes[idx + 1] if idx + 1 < len(subset_sizes) else None
                    ),
                },
                "data_leakage_audit": manifest_audit_entry(
                    sub_report, "split_files", sub_sha256
                ),
            }
            if "source_provenance" in source_meta:
                sub_manifest["source_provenance"] = source_meta["source_provenance"]
            if "source_csv_sha256" in source_meta:
                sub_manifest["source_csv_sha256"] = source_meta["source_csv_sha256"]
            if filter_summary is not None:
                sub_manifest["train_filtering"] = filter_summary
            _write_json_lf(sub_dir / "audit_report.json", sub_report)
            sub_manifest_path = sub_dir / "manifest.json"
            _write_json_lf(sub_manifest_path, sub_manifest)
            subsets_meta[str(size)] = {
                "size": size,
                "relative_dir": f"subsets/{size}",
                "train_sha256": sub_sha256["train"],
                "manifest_sha256": sha256_file(sub_manifest_path),
                "audit_status": sub_report["status"],
            }
            print(f"subset {size}: -> {sub_dir}")
        subsets_index = {
            "parent_manifest_file": "manifest.json",
            "parent_manifest_sha256": parent_manifest_sha256,
            "subset_sizes": subset_sizes,
            "subsets": subsets_meta,
        }
        _write_json_lf(args.output_dir / "subsets_index.json", subsets_index)

    print(f"manifest: {manifest_path}")
    print("Reminder: output split membership follows original ViLexNorm splits. Do not tune on test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
