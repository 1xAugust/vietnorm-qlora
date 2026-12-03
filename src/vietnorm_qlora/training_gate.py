"""Refuse to train on data without a PASS audit that matches the files on disk."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audit import NearDuplicateConfig, check_prepared_splits, sha256_file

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


def _check_training_data(train: Path, validation: Path, manifest_path: Path | None) -> None:
    for path in (train, validation):
        if any(marker in str(path.absolute()) for marker in PATTERN_MARKERS):
            raise TrainingDataError(f"rename or move, path looks like a file pattern: {path}")
    manifest, audit = _load_manifest(manifest_path or train.parent / "manifest.json")
    if audit.get("status") != "PASS":
        raise TrainingDataError("audit status is not PASS")
    if audit.get("has_leakage") is not False:
        raise TrainingDataError("audit has_leakage is not false")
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
