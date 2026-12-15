"""Run manifest creation, hardware/provenance capture, sanitization, and output protection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .audit import sha256_file
from .preflight import TRAIN_PACKAGES

RUN_MANIFEST_SCHEMA_VERSION = 1
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_EXISTING_RUN_MARKERS = ("run_manifest.json", "adapter_config.json")
_SENSITIVE_CLI_FLAGS = frozenset(
    {"--token", "--hf-token", "--api-key", "--password", "--secret", "--auth"}
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"hf_[A-Za-z0-9]{10,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{10,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\b(?:sk-|AIza)[A-Za-z0-9_\-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\b(bearer)\s+([^\s'\",;]+)"), r"\1 [REDACTED]"),
    (
        re.compile(
            r"(?i)\b(authorization|token|api[_-]?key|password|secret)\b(\s*[:=]\s*)['\"]?([^\s'\",;]+)"
        ),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(4)}"


def sanitize_text(text: str, *, max_length: int = 500) -> str:
    """Redact credentials/tokens and truncate overly long strings."""
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 3] + "..."
    return cleaned


def sanitize_cli_argv(argv: Sequence[str]) -> str:
    """Sanitize CLI arguments so credentials/tokens are never echoed into manifests."""
    sanitized: list[str] = []
    redact_next = False
    for raw_arg in argv:
        arg = str(raw_arg)
        if redact_next:
            sanitized.append("[REDACTED]")
            redact_next = False
            continue
        lowered = arg.lower()
        if lowered in _SENSITIVE_CLI_FLAGS:
            sanitized.append(arg)
            redact_next = True
            continue
        if "=" in arg:
            flag, _, _ = arg.partition("=")
            if any(
                key in flag.lower()
                for key in ("token", "secret", "password", "api-key", "api_key", "auth")
            ):
                sanitized.append(f"{flag}=[REDACTED]")
                continue
        sanitized.append(sanitize_text(arg, max_length=256))
    return " ".join(sanitized)


def sanitize_error(exc: BaseException, *, stage: str = "unknown") -> dict[str, Any]:
    """Produce a controlled diagnostic error object without echoing raw dataset text or secrets."""
    raw = str(exc)
    exc_type = type(exc).__name__
    err_no = getattr(exc, "errno", None)
    cuda_oom = "out of memory" in raw.lower() or exc_type == "OutOfMemoryError"

    if isinstance(exc, KeyboardInterrupt):
        safe_summary = "Interrupted by user or signal."
    elif isinstance(exc, ImportError):
        mod_name = getattr(exc, "name", None)
        safe_mod = sanitize_text(str(mod_name), max_length=80) if mod_name else "unknown"
        safe_summary = f"Missing required package/module: {safe_mod}"
    elif cuda_oom:
        safe_summary = f"CUDA out of memory during stage {stage!r}."
    elif "CUDA GPU is required" in raw:
        safe_summary = "CUDA GPU is required for 4-bit training."
    elif isinstance(exc, FileExistsError):
        safe_summary = "Output directory or file already exists; overwrite refused."
    elif isinstance(err_no, int) and err_no > 0:
        safe_summary = f"OSError errno={err_no} ({os.strerror(err_no)}) during stage {stage!r}."
    else:
        # Avoid echoing arbitrary third-party exception messages that could contain dataset rows.
        safe_summary = (
            f"{exc_type} during stage {stage!r}; raw exception text withheld from manifest "
            "to prevent dataset or credential exposure."
        )

    return {
        "type": exc_type,
        "stage": stage,
        "safe_summary": safe_summary,
        "errno": err_no if isinstance(err_no, int) else None,
        "cuda_oom": cuda_oom,
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write UTF-8 LF JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def write_exclusive_json(path: Path, payload: dict[str, Any]) -> None:
    """Create a JSON file atomically only if it does not already exist (no overwrite)."""
    if path.is_symlink():
        raise FileExistsError(f"Refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def _reject_symlink_chain(path: Path, stop_at: Path | None = None) -> None:
    cur = path
    while True:
        if cur.is_symlink():
            raise FileExistsError(f"Refusing symlink in run output path: {cur}")
        if stop_at is not None and cur == stop_at:
            break
        if cur.parent == cur:
            break
        cur = cur.parent


def allocate_run_dir(out_root: Path, run_id: str | None = None) -> tuple[str, Path]:
    """Exclusively allocate a fresh per-run directory without allowing overwrites or symlinks."""
    chosen_id = run_id if run_id is not None else generate_run_id()
    if not _RUN_ID_RE.fullmatch(chosen_id) or chosen_id in {".", ".."}:
        raise ValueError(
            f"Invalid --run-id {chosen_id!r}; use only ASCII letters, digits, '.', '_' or '-'."
        )

    _reject_symlink_chain(out_root)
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
    else:
        out_root.mkdir(parents=True, exist_ok=True)

    run_dir = out_root / chosen_id
    if run_dir.is_symlink():
        raise FileExistsError(f"Refusing symlink run output directory: {run_dir}")
    # Exclusive directory creation prevents two concurrent processes sharing the same run_dir.
    try:
        run_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite or share existing run directory: {run_dir}. "
            "Use a new --run-id or omit --run-id to generate a unique directory."
        ) from None
    return chosen_id, run_dir


def collect_git_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture current commit SHA, sanitized branch, and dirty flag without remote credentials."""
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
            raw_br = br.stdout.strip()
            result["branch"] = sanitize_text(raw_br, max_length=120) if raw_br else None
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
    except (OSError, subprocess.TimeoutExpired):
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


def read_cuda_peak_pair(torch_mod: Any) -> tuple[int | None, int | None]:
    """Return (max_memory_allocated_bytes, max_memory_reserved_bytes) or (None, None)."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not bool(cuda_mod.is_available()):
        return None, None
    alloc_fn = getattr(cuda_mod, "max_memory_allocated", None)
    res_fn = getattr(cuda_mod, "max_memory_reserved", None)
    try:
        alloc_b = int(alloc_fn()) if callable(alloc_fn) else None
        res_b = int(res_fn()) if callable(res_fn) else None
        return alloc_b, res_b
    except Exception:
        return None, None


def build_memory_summary(
    *,
    run_alloc_bytes: int | None,
    run_res_bytes: int | None,
    train_alloc_bytes: int | None,
    train_res_bytes: int | None,
) -> dict[str, int | float | None]:
    def _to_mb(val: int | None) -> float | None:
        return round(val / (1024**2), 2) if val is not None else None

    return {
        "run_peak_allocated_bytes": run_alloc_bytes,
        "run_peak_reserved_bytes": run_res_bytes,
        "run_peak_allocated_mb": _to_mb(run_alloc_bytes),
        "run_peak_reserved_mb": _to_mb(run_res_bytes),
        "training_peak_allocated_bytes": train_alloc_bytes,
        "training_peak_reserved_bytes": train_res_bytes,
        "training_peak_allocated_mb": _to_mb(train_alloc_bytes),
        "training_peak_reserved_mb": _to_mb(train_res_bytes),
    }


def _logical_param_numel(param: Any) -> tuple[int, bool]:
    """Return (logical_numel, is_quantized_storage) handling bitsandbytes Params4bit."""
    quant_state = getattr(param, "quant_state", None)
    if quant_state is not None:
        q_shape = getattr(quant_state, "shape", None)
        if q_shape is not None:
            q_numel_fn = getattr(q_shape, "numel", None)
            if callable(q_numel_fn):
                return int(q_numel_fn()), True
            logical = 1
            for dim in q_shape:
                logical *= int(dim)
            return logical, True
    if bool(getattr(param, "bnb_quantized", False)):
        return int(param.numel()), True
    return int(param.numel()), False


def collect_parameter_counts(model: Any) -> dict[str, int | float | str | None]:
    """Count logical model parameters vs trainable parameters vs quantized packed storage."""
    empty: dict[str, int | float | str | None] = {
        "total_parameters": None,
        "trainable_parameters": None,
        "trainable_ratio": None,
        "quantized_storage_elements": None,
        "parameter_storage_bytes": None,
        "count_method": None,
    }

    named_params = getattr(model, "named_parameters", None)
    raw_quant_elements = 0
    raw_storage_bytes: int | None = None
    has_quantized = False
    manual_total = 0
    manual_trainable = 0
    saw_params = False

    if callable(named_params):
        try:
            byte_sum = 0
            all_have_elem_size = True
            for _, param in named_params():
                saw_params = True
                storage_elems = int(param.numel())
                logical_elems, is_quant = _logical_param_numel(param)
                if is_quant:
                    has_quantized = True
                    raw_quant_elements += storage_elems
                manual_total += logical_elems
                if getattr(param, "requires_grad", False):
                    manual_trainable += int(param.numel())
                elem_size_fn = getattr(param, "element_size", None)
                if callable(elem_size_fn):
                    byte_sum += storage_elems * int(elem_size_fn())
                else:
                    all_have_elem_size = False
            if saw_params and all_have_elem_size:
                raw_storage_bytes = byte_sum
        except Exception:
            saw_params = False

    peft_counter = getattr(model, "get_nb_trainable_parameters", None)
    if callable(peft_counter):
        try:
            trainable, total = peft_counter()
            total_i = int(total)
            trainable_i = int(trainable)
            return {
                "total_parameters": total_i,
                "trainable_parameters": trainable_i,
                "trainable_ratio": round(trainable_i / total_i, 8) if total_i > 0 else None,
                "quantized_storage_elements": raw_quant_elements
                if has_quantized
                else (0 if saw_params else None),
                "parameter_storage_bytes": raw_storage_bytes,
                "count_method": "peft.get_nb_trainable_parameters",
            }
        except Exception:
            pass

    if not saw_params:
        return empty

    return {
        "total_parameters": manual_total,
        "trainable_parameters": manual_trainable,
        "trainable_ratio": round(manual_trainable / manual_total, 8) if manual_total > 0 else None,
        "quantized_storage_elements": raw_quant_elements if has_quantized else 0,
        "parameter_storage_bytes": raw_storage_bytes,
        "count_method": "named_parameters_quant_aware",
    }


def collect_artifact_checksums(run_dir: Path) -> dict[str, Any]:
    """Record checkpoints and saved file checksums inside run_dir without raw data."""
    if not run_dir.is_dir():
        return {"checkpoints": [], "artifacts": {}}
    artifacts: dict[str, dict[str, Any]] = {}
    checkpoints: list[str] = []
    for entry in sorted(run_dir.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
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


def select_best_dev_checkpoint(log_history: Any, run_dir: Path) -> dict[str, Any] | None:
    """Select the saved checkpoint with lowest finite Dev eval_loss (tie-break smallest global_step)."""
    if not isinstance(log_history, list):
        return None
    candidates: list[dict[str, Any]] = []
    for entry in log_history:
        if not isinstance(entry, dict) or "eval_loss" not in entry:
            continue
        raw_loss = entry["eval_loss"]
        raw_step = entry.get("step")
        if isinstance(raw_loss, bool) or not isinstance(raw_loss, (int, float)):
            continue
        loss_val = float(raw_loss)
        if not math.isfinite(loss_val):
            continue
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 1:
            continue
        raw_epoch = entry.get("epoch")
        epoch_val: float | None = None
        if not isinstance(raw_epoch, bool) and isinstance(raw_epoch, (int, float)):
            ep_f = float(raw_epoch)
            if math.isfinite(ep_f):
                epoch_val = ep_f
        candidates.append({"step": raw_step, "epoch": epoch_val, "eval_loss": loss_val})
    if not candidates:
        return None
    best = min(candidates, key=lambda c: (c["eval_loss"], c["step"]))
    ckpt_name = f"checkpoint-{best['step']}"
    return {
        "selection_split": "dev",
        "criterion": "lowest_dev_eval_loss_tiebreak_smallest_global_step",
        "decision_provenance": "specified_after_issue_12_test_baseline_before_issue_14_training",
        "forbid_test_tuning": True,
        "candidates": candidates,
        "selected_step": best["step"],
        "selected_epoch": best["epoch"],
        "selected_eval_loss": best["eval_loss"],
        "selected_checkpoint_dir": ckpt_name,
        "selected_checkpoint_exists": (run_dir / ckpt_name).is_dir(),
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
        command_argv: Sequence[str],
        model_id: str,
        model_revision: str | None,
        data_provenance: dict[str, Any],
        seed: int,
        hyperparameters: dict[str, Any],
        quantization_config: dict[str, Any],
        lora_config: dict[str, Any],
        environment: dict[str, Any],
        smoke_run: bool = False,
    ) -> None:
        self.manifest_path = run_dir / "run_manifest.json"
        self.run_dir = run_dir
        self._t0 = time.monotonic()
        self.stage = "init"
        self.payload: dict[str, Any] = {
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "run_dir_name": run_dir.name,
            "status": "running",
            "smoke_run": smoke_run,
            "command_sanitized": sanitize_cli_argv(command_argv),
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
                "quantized_storage_elements": None,
                "parameter_storage_bytes": None,
                "count_method": None,
            },
            "parameter_dtypes": None,
            "training_metrics": {
                "actual_steps": None,
                "train_loss": None,
                "eval_loss": None,
                "losses_finite": None,
            },
            "checkpoint_selection": None,
            "timing": {
                "started_at": utc_now_iso(),
                "ended_at": None,
                "total_run_seconds": None,
                "model_load_seconds": None,
                "train_seconds": None,
                "eval_seconds": None,
                "save_seconds": None,
            },
            "memory": build_memory_summary(
                run_alloc_bytes=None,
                run_res_bytes=None,
                train_alloc_bytes=None,
                train_res_bytes=None,
            ),
            "checkpoints": [],
            "artifacts": {},
            "artifact_tree_sha256": None,
            "artifact_collection_error": None,
            "error": None,
        }
        write_exclusive_json(self.manifest_path, self.payload)

    def update_environment(self, environment_updates: dict[str, Any]) -> None:
        self.payload["environment"].update(environment_updates)
        atomic_write_json(self.manifest_path, self.payload)

    def set_stage_timing(self, field: str, seconds: float) -> None:
        self.payload["timing"][field] = round(seconds, 3)

    def set_training_metrics(
        self,
        *,
        actual_steps: int | None,
        train_loss: float | None,
        eval_loss: float | None,
        losses_finite: bool | None,
    ) -> None:
        self.payload["training_metrics"] = {
            "actual_steps": actual_steps,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "losses_finite": losses_finite,
        }
        atomic_write_json(self.manifest_path, self.payload)

    def set_checkpoint_selection(self, selection: dict[str, Any] | None) -> None:
        self.payload["checkpoint_selection"] = selection
        atomic_write_json(self.manifest_path, self.payload)

    def update_model_and_params(
        self,
        *,
        resolved_model_revision: str | None,
        tokenizer_revision: str | None,
        parameter_counts: dict[str, int | float | str | None],
        parameter_dtypes: dict[str, Any] | None = None,
    ) -> None:
        self.payload["model"]["resolved_model_revision"] = resolved_model_revision
        self.payload["model"]["tokenizer_revision"] = tokenizer_revision
        self.payload["parameters"] = parameter_counts
        if parameter_dtypes is not None:
            self.payload["parameter_dtypes"] = parameter_dtypes
        atomic_write_json(self.manifest_path, self.payload)

    def finalize(
        self,
        *,
        status: str,
        memory: dict[str, int | float | None] | None = None,
        error: BaseException | None = None,
        stage: str | None = None,
    ) -> None:
        if status not in {"success", "failed", "interrupted"}:
            raise ValueError(f"Unsupported final run status: {status!r}")
        elapsed = round(time.monotonic() - self._t0, 3)
        self.payload["status"] = status
        self.payload["timing"]["ended_at"] = utc_now_iso()
        self.payload["timing"]["total_run_seconds"] = elapsed
        if memory is not None:
            self.payload["memory"] = memory
        self.payload["error"] = (
            sanitize_error(error, stage=stage or self.stage) if error is not None else None
        )
        try:
            artifact_info = collect_artifact_checksums(self.run_dir)
            self.payload["checkpoints"] = artifact_info["checkpoints"]
            self.payload["artifacts"] = artifact_info["artifacts"]
            self.payload["artifact_tree_sha256"] = hashlib.sha256(
                json.dumps(artifact_info, sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.payload["artifact_collection_error"] = None
        except Exception as post_exc:
            # Never mask the primary error or leave status='running' if post-scan fails.
            self.payload["artifact_collection_error"] = sanitize_error(
                post_exc, stage="finalize_artifacts"
            )
        atomic_write_json(self.manifest_path, self.payload)
