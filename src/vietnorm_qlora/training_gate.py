"""Refuse to train on data without a PASS audit that matches the files on disk."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audit import (
    AUDIT_POLICY_VERSION,
    PASS_STATUSES,
    REQUIRED_SPLITS,
    NearDuplicateConfig,
    check_prepared_splits,
    sha256_file,
)

# load_dataset expands glob patterns and "::" URL chains, so it could open another file.
PATTERN_MARKERS = ("*", "?", "[", "]", "{", "}", "::")
# Loosest approved near-duplicate threshold; lower is stricter. Changing it needs approval.
MAX_NEAR_THRESHOLD = 0.85
ACCEPTED_SCOPES = ("before_subset", "split_files")


class TrainingDataError(ValueError):
    """Training data is not covered by a valid PASS audit."""


def _load_manifest(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (manifest, its audit entry)."""
    if not manifest_path.is_file():
        raise TrainingDataError(f"manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        # The parser error is dropped: it must not echo file content.
        raise TrainingDataError(f"manifest is not valid UTF-8 JSON: {manifest_path}") from None
    audit = manifest.get("data_leakage_audit") if isinstance(manifest, dict) else None
    if not isinstance(audit, dict):
        raise TrainingDataError("manifest has no data_leakage_audit object")
    return manifest, audit


def _check_near_duplicate_config(config: object) -> None:
    if not isinstance(config, dict):
        raise TrainingDataError("audit has no near_duplicate_config object")
    threshold = config.get("threshold")
    # The comparison is false for NaN; type() excludes bool and int.
    if type(threshold) is not float or not 0 < threshold <= MAX_NEAR_THRESHOLD:
        raise TrainingDataError(
            "audit near_duplicate_config threshold must be a number above 0 and at most "
            f"{MAX_NEAR_THRESHOLD}"
        )
    expected = NearDuplicateConfig(threshold=threshold).to_dict()
    if config.keys() != expected.keys() or any(
        type(config[key]) is not type(value) or config[key] != value
        for key, value in expected.items()
    ):
        raise TrainingDataError("audit near_duplicate_config is not the approved configuration")


def check_training_data(train: Path, validation: Path, manifest_path: Path | None = None) -> None:
    """Raise TrainingDataError unless both files are the audited train and dev splits.

    The manifest defaults to ``manifest.json`` next to the training file.
    """
    try:
        _check_training_data(train, validation, manifest_path)
    except OSError as e:
        reason = e.strerror or type(e).__name__
        raise TrainingDataError(f"cannot read {e.filename}: {reason}") from None


def _require_nonneg_int(mapping: dict[str, Any], key: str, context: str) -> int:
    val = mapping.get(key)
    if type(val) is not int or val < 0:
        raise TrainingDataError(f"audit {context}[{key!r}] must be a non-negative integer")
    return val


def _check_policy_and_collisions(audit: dict[str, Any]) -> None:
    if audit.get("audit_policy_version") != AUDIT_POLICY_VERSION:
        raise TrainingDataError(
            f"audit_policy_version must be {AUDIT_POLICY_VERSION!r}"
        )
    status = audit.get("status")
    if status not in PASS_STATUSES:
        raise TrainingDataError("audit status must be PASS or PASS_WITH_WARNINGS")
    if audit.get("has_leakage") is not False:
        raise TrainingDataError("audit has_leakage is not false")

    warnings = audit.get("warnings")
    has_warnings = audit.get("has_warnings")
    if not isinstance(warnings, list) or not all(isinstance(w, str) and w for w in warnings):
        raise TrainingDataError("audit warnings must be a list of non-empty strings")
    if type(has_warnings) is not bool:
        raise TrainingDataError("audit has_warnings must be a boolean")
    if status == "PASS_WITH_WARNINGS":
        if not has_warnings or not warnings:
            raise TrainingDataError("PASS_WITH_WARNINGS audit must record warnings")
    elif has_warnings or warnings:
        raise TrainingDataError("PASS audit must not have warnings")

    internal = audit.get("internal_collisions")
    cross = audit.get("cross_split_collisions")
    if not isinstance(internal, dict) or not isinstance(cross, dict):
        raise TrainingDataError("audit must include internal_collisions and cross_split_collisions")

    for split_name in REQUIRED_SPLITS:
        entry = internal.get(split_name)
        if not isinstance(entry, dict):
            raise TrainingDataError(f"audit internal_collisions missing {split_name!r}")
        for key in ("exact_pair_duplicates", "inconsistent_target"):
            if _require_nonneg_int(entry, key, f"internal_collisions[{split_name!r}]") != 0:
                raise TrainingDataError(
                    f"audit internal_collisions[{split_name!r}][{key!r}] must be 0"
                )

    for pair in ("train-dev", "train-test"):
        entry = cross.get(pair)
        if not isinstance(entry, dict):
            raise TrainingDataError(f"audit cross_split_collisions missing {pair!r}")
        for key in (
            "exact_original",
            "exact_full_pair",
            "inconsistent_target",
            "near_duplicate_original",
        ):
            if _require_nonneg_int(entry, key, f"cross_split_collisions[{pair!r}]") != 0:
                raise TrainingDataError(
                    f"audit cross_split_collisions[{pair!r}][{key!r}] must be 0"
                )

    dev_test = cross.get("dev-test")
    if not isinstance(dev_test, dict):
        raise TrainingDataError("audit cross_split_collisions missing 'dev-test'")
    for key in ("exact_original", "exact_full_pair", "inconsistent_target"):
        if _require_nonneg_int(dev_test, key, "cross_split_collisions['dev-test']") != 0:
            raise TrainingDataError(
                f"audit cross_split_collisions['dev-test'][{key!r}] must be 0"
            )
    dev_test_near = _require_nonneg_int(
        dev_test, "near_duplicate_original", "cross_split_collisions['dev-test']"
    )
    if status == "PASS" and dev_test_near != 0:
        raise TrainingDataError("PASS audit cannot have dev-test near_duplicate_original > 0")
    if status == "PASS_WITH_WARNINGS" and dev_test_near == 0:
        raise TrainingDataError("PASS_WITH_WARNINGS requires dev-test near_duplicate_original > 0")

    split_sizes = audit.get("split_sizes")
    if not isinstance(split_sizes, dict):
        raise TrainingDataError("audit must include split_sizes")
    for split_name in REQUIRED_SPLITS:
        count = _require_nonneg_int(split_sizes, split_name, "split_sizes")
        total_rows = _require_nonneg_int(
            internal[split_name], "total_rows", f"internal_collisions[{split_name!r}]"
        )
        if count <= 0 or count != total_rows:
            raise TrainingDataError(
                f"audit split_sizes[{split_name!r}] must match internal total_rows > 0"
            )

    collision_totals = audit.get("collision_totals")
    if not isinstance(collision_totals, dict):
        raise TrainingDataError("audit must include collision_totals")
    expected_totals = {
        "cross_split_exact_full_pair": sum(
            _require_nonneg_int(cross[p], "exact_full_pair", f"cross_split_collisions[{p!r}]")
            for p in ("train-dev", "train-test", "dev-test")
        ),
        "cross_split_exact_original": sum(
            _require_nonneg_int(cross[p], "exact_original", f"cross_split_collisions[{p!r}]")
            for p in ("train-dev", "train-test", "dev-test")
        ),
        "cross_split_inconsistent_target": sum(
            _require_nonneg_int(cross[p], "inconsistent_target", f"cross_split_collisions[{p!r}]")
            for p in ("train-dev", "train-test", "dev-test")
        ),
        "cross_split_near_duplicate_original": sum(
            _require_nonneg_int(cross[p], "near_duplicate_original", f"cross_split_collisions[{p!r}]")
            for p in ("train-dev", "train-test", "dev-test")
        ),
        "internal_exact_pair_duplicates": sum(
            _require_nonneg_int(internal[s], "exact_pair_duplicates", f"internal_collisions[{s!r}]")
            for s in REQUIRED_SPLITS
        ),
        "internal_inconsistent_target": sum(
            _require_nonneg_int(internal[s], "inconsistent_target", f"internal_collisions[{s!r}]")
            for s in REQUIRED_SPLITS
        ),
    }
    for key, expected_val in expected_totals.items():
        actual_val = _require_nonneg_int(collision_totals, key, "collision_totals")
        if actual_val != expected_val:
            raise TrainingDataError(
                f"audit collision_totals[{key!r}] does not match detailed collisions"
            )


def _check_training_data(train: Path, validation: Path, manifest_path: Path | None) -> None:
    for path in (train, validation):
        if any(marker in str(path.absolute()) for marker in PATTERN_MARKERS):
            raise TrainingDataError(f"rename or move, path looks like a file pattern: {path}")
    manifest, audit = _load_manifest(manifest_path or train.parent / "manifest.json")
    _check_policy_and_collisions(audit)
    if audit.get("audit_scope") not in ACCEPTED_SCOPES:
        raise TrainingDataError(f"audit_scope must be one of {', '.join(ACCEPTED_SCOPES)}")
    _check_near_duplicate_config(audit.get("near_duplicate_config"))
    hashes = audit.get("split_sha256")
    if not isinstance(hashes, dict):
        raise TrainingDataError("audit has no split_sha256 (manifest from an older version?)")
    # Compares recorded hashes only: the test file is never opened for training.
    try:
        check_prepared_splits(manifest, hashes)
    except ValueError as e:
        raise TrainingDataError(str(e)) from None
    for name, path in (("train", train), ("dev", validation)):
        if not path.is_file():
            raise TrainingDataError(f"{name} file not found: {path}")
        if hashes.get(name) != sha256_file(path):
            raise TrainingDataError(f"file does not match audited split_sha256[{name!r}]: {path}")
