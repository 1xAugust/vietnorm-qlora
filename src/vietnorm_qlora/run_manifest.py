"""Run manifest creation, hardware/provenance capture, sanitization, and output protection."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .audit import sha256_file
from .preflight import TRAIN_PACKAGES

RUN_MANIFEST_SCHEMA_VERSION = 1
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_EXISTING_RUN_MARKERS = ("run_manifest.json", "adapter_config.json")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"hf_[A-Za-z0-9]{10,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{10,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\b(?:sk-|AIza)[A-Za-z0-9_\-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\b(bearer)\s+([^\s'\",;]+)"), r"\1 [REDACTED]"),
    (
        re.compile(r"(?i)\b(authorization|token|api[_-]?key|password|secret)\b(\s*[:=]\s*)['\"]?([^\s'\",;]+)"),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(4)}"


def sanitize_text(text: str, *, max_length: int = 1000) -> str:
    """Redact credentials/tokens and truncate overly long error messages."""
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 3] + "..."
    return cleaned


def sanitize_error(exc: BaseException) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": sanitize_text(str(exc)),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write UTF-8 LF JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def allocate_run_dir(out_root: Path, run_id: str | None = None) -> tuple[str, Path]:
    """Allocate a fresh non-empty-guarded directory for a single run."""
    chosen_id = run_id if run_id is not None else generate_run_id()
    if not _RUN_ID_RE.fullmatch(chosen_id) or chosen_id in {".", ".."}:
        raise ValueError(
            f"Invalid --run-id {chosen_id!r}; use only ASCII letters, digits, '.', '_' or '-'."
        )

    if out_root.exists():
        if not out_root.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_root}")
        has_marker = any((out_root / marker).exists() for marker in _EXISTING_RUN_MARKERS)
        has_ckpt = any(out_root.glob("checkpoint-*"))
        if has_marker or has_ckpt:
            raise FileExistsError(
                f"Output root {out_root} already contains artifacts from an earlier run; "
                "specify a parent output directory instead."
            )

    run_dir = out_root / chosen_id
    if run_dir.exists():
        if not run_dir.is_dir() or any(run_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty run directory: {run_dir}. "
                "Use a new --run-id or omit --run-id to generate a unique directory."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    return chosen_id, run_dir


def collect_git_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture current commit SHA, branch, and dirty flag without failing outside git."""
    result: dict[str, Any] = {"commit_sha": None, "branch": None, "dirty": None}
    if shutil.which("git") is None:
        return result
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode == 0:
            result["commit_sha"] = sha.stdout.strip() or None
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if br.returncode == 0:
            result["branch"] = br.stdout.strip() or None
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            result["dirty"] = bool(st.stdout.strip())
    except OSError:
        pass
    except subprocess.TimeoutExpired:
        pass
    return result


def collect_nvidia_smi_metadata() -> dict[str, Any]:
    """Query nvidia-smi if present; returns None fields when unavailable."""
    info: dict[str, Any] = {
        "driver_version": None,
        "nvidia_smi_gpu_name": None,
        "nvidia_smi_vram_mb": None,
    }
    if shutil.which("nvidia-smi") is None:
        return info
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                info["nvidia_smi_gpu_name"] = parts[0] or None
                try:
                    info["nvidia_smi_vram_mb"] = int(float(parts[1]))
                except ValueError:
                    pass
                info["driver_version"] = parts[2] or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return info


def collect_package_versions(modules: dict[str, Any]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRAIN_PACKAGES:
        mod = modules.get(pkg)
        if mod is not None:
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
    return versions


def collect_cuda_device_info(torch_mod: Any) -> dict[str, Any]:
    """Collect CUDA runtime device details without inventing values when inactive."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
    cuda_ok = bool(cuda_mod is not None and cuda_mod.is_available())
    gpu_name = None
    gpu_vram_gb = None
    if cuda_ok:
        try:
            gpu_name = cuda_mod.get_device_name(0)
            props = cuda_mod.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
        except Exception:
            pass
    return {
        "cuda_available": cuda_ok,
        "cuda_version": cuda_ver,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        **collect_nvidia_smi_metadata(),
    }


def reset_cuda_peak_memory(torch_mod: Any) -> None:
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and bool(cuda_mod.is_available()):
        reset_fn = getattr(cuda_mod, "reset_peak_memory_stats", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass


def collect_cuda_peak_memory(torch_mod: Any) -> dict[str, int | float | None]:
    cuda_mod = getattr(torch_mod, "cuda", None)
    empty: dict[str, int | float | None] = {
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "peak_allocated_mb": None,
        "peak_reserved_mb": None,
    }
    if cuda_mod is None or not bool(cuda_mod.is_available()):
        return empty
    alloc_fn = getattr(cuda_mod, "max_memory_allocated", None)
    res_fn = getattr(cuda_mod, "max_memory_reserved", None)
    try:
        alloc_b = int(alloc_fn()) if callable(alloc_fn) else None
        res_b = int(res_fn()) if callable(res_fn) else None
    except Exception:
        return empty
    return {
        "peak_allocated_bytes": alloc_b,
        "peak_reserved_bytes": res_b,
        "peak_allocated_mb": round(alloc_b / (1024**2), 2) if alloc_b is not None else None,
        "peak_reserved_mb": round(res_b / (1024**2), 2) if res_b is not None else None,
    }


def collect_parameter_counts(model: Any) -> dict[str, int | float | None]:
    empty: dict[str, int | float | None] = {
        "total_parameters": None,
        "trainable_parameters": None,
        "trainable_ratio": None,
    }
    named_params = getattr(model, "named_parameters", None)
    if not callable(named_params):
        return empty
    try:
        total = 0
        trainable = 0
        for _, param in named_params():
            numel = int(param.numel())
            total += numel
            if getattr(param, "requires_grad", False):
                trainable += numel
    except Exception:
        return empty
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_ratio": round(trainable / total, 8) if total > 0 else None,
    }


def collect_artifact_checksums(run_dir: Path) -> dict[str, Any]:
    """Record checkpoints and saved file checksums inside run_dir without raw data."""
    if not run_dir.is_dir():
        return {"checkpoints": [], "artifacts": {}}
    artifacts: dict[str, dict[str, Any]] = {}
    checkpoints: list[str] = []
    for entry in sorted(run_dir.rglob("*")):
        if not entry.is_file():
            continue
        rel = entry.relative_to(run_dir).as_posix()
        if rel == "run_manifest.json" or rel.endswith(".tmp"):
            continue
        artifacts[rel] = {
            "bytes": entry.stat().st_size,
            "sha256": sha256_file(entry),
        }
        top_part = rel.split("/", 1)[0]
        if top_part.startswith("checkpoint-") and top_part not in checkpoints:
            checkpoints.append(top_part)
    return {
        "checkpoints": checkpoints,
        "artifacts": artifacts,
    }


def collect_data_provenance(
    train_path: Path,
    validation_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Summarize audited data manifest metadata and hashes without copying corpus rows."""
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_entry = manifest_data.get("data_leakage_audit", {})
    split_counts = manifest_data.get("split_counts", {})
    train_counts = split_counts.get("train", {}) if isinstance(split_counts, dict) else {}
    return {
        "data_manifest_file": manifest_path.name,
        "data_manifest_sha256": sha256_file(manifest_path),
        "train_sha256": sha256_file(train_path),
        "dev_sha256": sha256_file(validation_path),
        "dataset_identifier": manifest_data.get("dataset_identifier"),
        "dataset_revision": (
            manifest_data.get("resolved_revision") or manifest_data.get("requested_revision")
        ),
        "subset_size": train_counts.get("after_subset"),
        "audit_policy_version": audit_entry.get("audit_policy_version"),
        "data_audit_status": audit_entry.get("status"),
    }


def resolve_hf_revision(obj: Any, fallback: str | None) -> str | None:
    cfg = getattr(obj, "config", None)
    for target in (obj, cfg):
        if target is None:
            continue
        commit = getattr(target, "_commit_hash", None)
        if isinstance(commit, str) and commit:
            return commit
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        for key in ("_commit_hash", "revision"):
            val = init_kwargs.get(key)
            if isinstance(val, str) and val:
                return val
    return fallback


class RunManifestTracker:
    """Manage atomic lifecycle updates of run_manifest.json inside a per-run directory."""

    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        repo_root: Path,
        command_argv: list[str],
        model_id: str,
        model_revision: str | None,
        data_provenance: dict[str, Any],
        seed: int,
        hyperparameters: dict[str, Any],
        quantization_config: dict[str, Any],
        lora_config: dict[str, Any],
        environment: dict[str, Any],
    ) -> None:
        self.manifest_path = run_dir / "run_manifest.json"
        self.run_dir = run_dir
        self._t0 = time.monotonic()
        self.payload: dict[str, Any] = {
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "run_dir_name": run_dir.name,
            "status": "running",
            "command_sanitized": sanitize_text(" ".join(command_argv)),
            "git": collect_git_metadata(repo_root),
            "model": {
                "base_model_identifier": model_id,
                "requested_model_revision": model_revision,
                "resolved_model_revision": None,
                "tokenizer_revision": None,
            },
            "data": data_provenance,
            "seed": seed,
            "hyperparameters": hyperparameters,
            "quantization_config": quantization_config,
            "lora_config": lora_config,
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                **environment,
            },
            "parameters": {
                "total_parameters": None,
                "trainable_parameters": None,
                "trainable_ratio": None,
            },
            "timing": {
                "started_at": utc_now_iso(),
                "ended_at": None,
                "wall_time_seconds": None,
            },
            "memory": {
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
                "peak_allocated_mb": None,
                "peak_reserved_mb": None,
            },
            "checkpoints": [],
            "artifacts": {},
            "artifact_tree_sha256": None,
            "error": None,
        }
        atomic_write_json(self.manifest_path, self.payload)

    def update_model_and_params(
        self,
        *,
        resolved_model_revision: str | None,
        tokenizer_revision: str | None,
        parameter_counts: dict[str, int | float | None],
    ) -> None:
        self.payload["model"]["resolved_model_revision"] = resolved_model_revision
        self.payload["model"]["tokenizer_revision"] = tokenizer_revision
        self.payload["parameters"] = parameter_counts
        atomic_write_json(self.manifest_path, self.payload)

    def finalize(
        self,
        *,
        status: str,
        memory: dict[str, int | float | None] | None = None,
        error: BaseException | None = None,
    ) -> None:
        if status not in {"success", "failed", "interrupted"}:
            raise ValueError(f"Unsupported final run status: {status!r}")
        elapsed = round(time.monotonic() - self._t0, 3)
        self.payload["status"] = status
        self.payload["timing"]["ended_at"] = utc_now_iso()
        self.payload["timing"]["wall_time_seconds"] = elapsed
        if memory is not None:
            self.payload["memory"] = memory
        artifact_info = collect_artifact_checksums(self.run_dir)
        self.payload["checkpoints"] = artifact_info["checkpoints"]
        self.payload["artifacts"] = artifact_info["artifacts"]
        digest = hashlib.sha256(
            json.dumps(artifact_info, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.payload["artifact_tree_sha256"] = digest
        self.payload["error"] = sanitize_error(error) if error is not None else None
        atomic_write_json(self.manifest_path, self.payload)
