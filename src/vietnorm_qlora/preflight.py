"""CPU-safe preflight checks for QLoRA training without downloading models or datasets."""
from __future__ import annotations

import importlib
import inspect
import json
import platform
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .training_gate import TrainingDataError, check_training_data

REFERENCE_ENV_PATH = Path(__file__).resolve().parents[2] / "envs" / "colab-t4.json"

REFERENCE_PACKAGES = {
    "torch": "2.8.0",
    "transformers": "4.57.6",
    "trl": "0.29.1",
    "peft": "0.18.1",
    "accelerate": "1.10.1",
    "bitsandbytes": "0.49.2",
    "datasets": "4.8.5",
    "sentencepiece": "0.2.1",
}

COMPATIBLE_VERSION_RANGES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "torch": ((2, 5, 0), (2, 10, 0)),
    "transformers": ((4, 50, 0), (5, 0, 0)),
    "trl": ((0, 20, 0), (0, 30, 0)),
    "peft": ((0, 15, 0), (0, 20, 0)),
    "accelerate": ((1, 6, 0), (1, 12, 0)),
    "bitsandbytes": ((0, 45, 0), (0, 50, 0)),
    "datasets": ((3, 0, 0), (5, 0, 0)),
    "sentencepiece": ((0, 2, 0), (0, 3, 0)),
}

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")

TRAIN_PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "sentencepiece",
)

REQUIRED_SFT_CONFIG_PARAMS = (
    "output_dir",
    "num_train_epochs",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "fp16",
    "bf16",
    "max_length",
    "completion_only_loss",
    "gradient_checkpointing",
    "save_strategy",
    "eval_strategy",
    "logging_steps",
    "logging_nan_inf_filter",
    "max_steps",
    "report_to",
    "seed",
)

REQUIRED_BNB_PARAMS = (
    "load_in_4bit",
    "bnb_4bit_quant_type",
    "bnb_4bit_use_double_quant",
    "bnb_4bit_compute_dtype",
)

REQUIRED_LORA_PARAMS = (
    "r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "bias",
    "task_type",
)

REQUIRED_TRAINER_PARAMS = (
    "model",
    "args",
    "train_dataset",
    "eval_dataset",
    "processing_class",
    "peft_config",
)


def _missing_params(obj: object, required: tuple[str, ...]) -> list[str]:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return list(required)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return []
    return [name for name in required if name not in params]


def check_api_signatures(modules: dict[str, Any]) -> list[str]:
    """Verify required classes/arguments exist without instantiating models or downloading."""
    errors: list[str] = []
    transformers = modules["transformers"]
    peft = modules["peft"]
    trl = modules["trl"]

    checks = (
        ("transformers.BitsAndBytesConfig", getattr(transformers, "BitsAndBytesConfig", None), REQUIRED_BNB_PARAMS),
        ("peft.LoraConfig", getattr(peft, "LoraConfig", None), REQUIRED_LORA_PARAMS),
        ("trl.SFTConfig", getattr(trl, "SFTConfig", None), REQUIRED_SFT_CONFIG_PARAMS),
        ("trl.SFTTrainer", getattr(trl, "SFTTrainer", None), REQUIRED_TRAINER_PARAMS),
    )
    for label, symbol, required in checks:
        if symbol is None:
            errors.append(f"Missing symbol: {label}")
            continue
        missing = _missing_params(symbol, required)
        if missing:
            errors.append(
                f"{label} is missing required parameter(s): {', '.join(missing)} "
                "(check envs/colab-t4-requirements.txt)"
            )

    for cls_name in ("AutoModelForCausalLM", "AutoTokenizer"):
        cls = getattr(transformers, cls_name, None)
        loader = getattr(cls, "from_pretrained", None) if cls is not None else None
        if loader is None:
            errors.append(f"Missing method: transformers.{cls_name}.from_pretrained")
        else:
            missing = _missing_params(loader, ("revision",))
            if missing:
                errors.append(
                    f"transformers.{cls_name}.from_pretrained does not accept 'revision'"
                )
    return errors


def _extract_texts(row: dict[str, Any]) -> tuple[str, str]:
    if "prompt" in row and "completion" in row:
        prompt_parts = [
            m.get("content", "")
            for m in row["prompt"]
            if isinstance(m, dict) and isinstance(m.get("content"), str)
        ]
        comp_parts = [
            m.get("content", "")
            for m in row["completion"]
            if isinstance(m, dict) and isinstance(m.get("content"), str)
        ]
        return "\n".join(prompt_parts), "\n".join(comp_parts)
    if "original" in row and "normalized" in row:
        return str(row["original"]), str(row["normalized"])
    return "", ""


def _parse_version_tuple(version_str: str) -> tuple[int, int, int] | None:
    match = _VERSION_RE.match(version_str.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def _load_reference_env_metadata() -> tuple[dict[str, str], bool, dict[str, Any]]:
    if REFERENCE_ENV_PATH.is_file():
        try:
            data = json.loads(REFERENCE_ENV_PATH.read_text(encoding="utf-8"))
            verified = bool(data.get("verified_on_colab_t4", False))
            smoke_meta = data.get("smoke_verification")
            smoke_dict = dict(smoke_meta) if isinstance(smoke_meta, dict) else {}
            pkgs = data.get("packages")
            if isinstance(pkgs, dict) and all(
                isinstance(k, str) and isinstance(v, str) for k, v in pkgs.items()
            ):
                return dict(pkgs), verified, smoke_dict
            return dict(REFERENCE_PACKAGES), verified, smoke_dict
        except (OSError, ValueError):
            pass
    return dict(REFERENCE_PACKAGES), False, {}


def _matches_verified_smoke_runtime(
    *,
    cuda_available: bool,
    py_tuple: tuple[int, int, int],
    actual_packages: dict[str, str],
    smoke_meta: dict[str, Any],
) -> bool:
    if not cuda_available:
        return False
    obs_pkgs = smoke_meta.get("observed_packages")
    if not isinstance(obs_pkgs, dict) or not obs_pkgs:
        return False
    exp_py = _parse_version_tuple(str(smoke_meta.get("python", "")))
    if exp_py is None or py_tuple[:2] != exp_py[:2]:
        return False
    for pkg, exp_ver in obs_pkgs.items():
        actual_parsed = _parse_version_tuple(str(actual_packages.get(pkg, "")))
        exp_parsed = _parse_version_tuple(str(exp_ver))
        if actual_parsed is None or exp_parsed is None or actual_parsed != exp_parsed:
            return False
    return True


def check_package_versions(
    versions: dict[str, str],
    reference_packages: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Compare installed runtime versions against compatible bounds and pinned reference."""
    warnings: list[str] = []
    errors: list[str] = []
    for pkg in TRAIN_PACKAGES:
        actual = versions.get(pkg)
        if not actual:
            continue
        parsed = _parse_version_tuple(actual)
        bounds = COMPATIBLE_VERSION_RANGES.get(pkg)
        pinned = reference_packages.get(pkg)
        if parsed is None:
            warnings.append(f"{pkg} version {actual!r} could not be parsed cleanly.")
            continue
        if bounds is not None:
            min_v, max_v = bounds
            if not (min_v <= parsed < max_v):
                min_s = ".".join(map(str, min_v))
                max_s = ".".join(map(str, max_v))
                errors.append(
                    f"{pkg}=={actual} is outside compatible range >={min_s},<{max_s} "
                    f"(reference: {pinned})"
                )
                continue
        if pinned is not None:
            pinned_tuple = _parse_version_tuple(pinned)
            if pinned_tuple is not None and parsed != pinned_tuple:
                warnings.append(
                    f"{pkg}=={actual} is within compatible range but differs from "
                    f"reference pin {pinned}"
                )
    return warnings, errors


def inspect_sequence_truncation_risk(
    train_path: Path,
    validation_path: Path,
    *,
    max_length: int = 512,
    completion_only_loss: bool = True,
) -> dict[str, Any]:
    """Estimate truncation risk via char/word heuristics (not an actual tokenizer run)."""
    stats: dict[str, Any] = {
        "method": "char_and_whitespace_heuristic_not_tokenizer",
        "max_length": max_length,
        "completion_only_loss": completion_only_loss,
        "splits": {},
        "at_risk_total": 0,
        "warnings": [],
        "note": (
            "Char/whitespace heuristic only; verify exact tokenized sequence and completion "
            "lengths with the actual Qwen AutoTokenizer before training."
        ),
    }
    # Conservative token heuristic for Vietnamese subwords (~2.2 chars/token + chat overhead)
    char_threshold = max(64, int(max_length * 2.0))
    for split_name, path in (("train", train_path), ("validation", validation_path)):
        count = 0
        max_total_chars = 0
        max_ws_tokens = 0
        at_risk = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                p_text, c_text = _extract_texts(row)
                total_chars = len(p_text) + len(c_text)
                ws_tokens = len(p_text.split()) + len(c_text.split())
                count += 1
                if total_chars > max_total_chars:
                    max_total_chars = total_chars
                if ws_tokens > max_ws_tokens:
                    max_ws_tokens = ws_tokens
                # Vietnamese subwords can be ~2x whitespace words; flag conservative risk
                if total_chars >= char_threshold or ws_tokens * 2 >= max_length:
                    at_risk += 1
        stats["splits"][split_name] = {
            "rows": count,
            "max_total_chars": max_total_chars,
            "max_whitespace_words": max_ws_tokens,
            "records_near_truncation": at_risk,
        }
        stats["at_risk_total"] += at_risk

    if completion_only_loss and stats["at_risk_total"] > 0:
        stats["warnings"].append(
            f"{stats['at_risk_total']} record(s) have high character/word length relative to "
            f"max_length={max_length}; verify tokenized lengths to ensure completion_only_loss "
            "does not mask all labels to -100."
        )
    return stats


def run_preflight(
    train_path: Path,
    validation_path: Path,
    *,
    manifest_path: Path | None = None,
    out_dir: Path = Path("outputs/qwen15b-qlora"),
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    model_revision: str | None = None,
    max_length: int = 512,
    completion_only_loss: bool = True,
    min_free_disk_gb: float = 8.0,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> tuple[int, dict[str, Any]]:
    """Run offline environment, API, data-gate, CUDA and disk checks."""
    reference_packages, verified_on_colab_t4, smoke_meta = _load_reference_env_metadata()
    py_ver = platform.python_version()
    py_tuple = sys.version_info[:3]
    version_warnings: list[str] = []
    version_errors: list[str] = []
    if py_tuple < (3, 10):
        version_errors.append(f"Python {py_ver} is below required >=3.10")
    elif py_tuple >= (3, 13):
        version_warnings.append(
            f"Python {py_ver} is outside Colab T4 reference range >=3.10,<3.13"
        )

    report: dict[str, Any] = {
        "status": "FAIL",
        "verified_on_colab_t4": verified_on_colab_t4,
        "reference_recipe_verified_on_colab_t4": verified_on_colab_t4,
        "reference_verification_run_id": smoke_meta.get("run_id"),
        "current_runtime_preflight_passed": False,
        "current_runtime_matches_verified_smoke": False,
        "python_version": py_ver,
        "reference_env_file": "envs/colab-t4.json",
        "reference_packages": reference_packages,
        "model_id": model_id,
        "model_revision": model_revision,
        "data_gate": "pending",
        "audit_policy_version": None,
        "data_audit_status": None,
        "truncation_risk": None,
        "packages": {},
        "missing_packages": [],
        "version_warnings": version_warnings,
        "version_errors": version_errors,
        "api_errors": [],
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "disk_free_gb": None,
        "errors": list(version_errors),
    }

    try:
        check_training_data(train_path, validation_path, manifest_path)
        report["data_gate"] = "PASS"
    except TrainingDataError as e:
        report["data_gate"] = "FAIL"
        report["errors"].append(f"Data gate refused: {e}")
        return 2, report

    resolved_manifest = manifest_path or (train_path.parent / "manifest.json")
    if resolved_manifest.is_file():
        manifest_obj = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        audit_obj = manifest_obj.get("data_leakage_audit", {})
        if isinstance(audit_obj, dict):
            report["audit_policy_version"] = audit_obj.get("audit_policy_version")
            report["data_audit_status"] = audit_obj.get("status")

    report["truncation_risk"] = inspect_sequence_truncation_risk(
        train_path,
        validation_path,
        max_length=max_length,
        completion_only_loss=completion_only_loss,
    )

    probe_target = out_dir if out_dir.exists() else out_dir.parent
    if not probe_target.exists():
        probe_target = Path.cwd()
    free_bytes = shutil.disk_usage(probe_target).free
    free_gb = round(free_bytes / (1024**3), 2)
    report["disk_free_gb"] = free_gb
    if free_gb < min_free_disk_gb:
        report["errors"].append(
            f"Low free disk space ({free_gb} GB < {min_free_disk_gb} GB required) at {probe_target}"
        )

    modules: dict[str, Any] = {}
    for pkg in TRAIN_PACKAGES:
        try:
            mod = import_fn(pkg)
            modules[pkg] = mod
            report["packages"][pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            report["missing_packages"].append(pkg)

    pkg_warnings, pkg_errors = check_package_versions(
        report["packages"], reference_packages
    )
    report["version_warnings"].extend(pkg_warnings)
    report["version_errors"].extend(pkg_errors)
    report["errors"].extend(pkg_errors)

    if report["missing_packages"]:
        report["errors"].append(
            "Missing training package(s): "
            + ", ".join(report["missing_packages"])
            + " (install in a dedicated GPU venv via envs/colab-t4-requirements.txt)"
        )
        return 2, report

    api_errors = check_api_signatures(modules)
    report["api_errors"] = api_errors
    report["errors"].extend(api_errors)

    torch = modules["torch"]
    cuda_ok = bool(torch.cuda.is_available())
    report["cuda_available"] = cuda_ok
    if not cuda_ok:
        report["errors"].append("CUDA GPU not detected (torch.cuda.is_available() is False)")
    else:
        try:
            report["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            report["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        except Exception:
            pass

    report["current_runtime_matches_verified_smoke"] = (
        verified_on_colab_t4
        and _matches_verified_smoke_runtime(
            cuda_available=cuda_ok,
            py_tuple=py_tuple,
            actual_packages=report["packages"],
            smoke_meta=smoke_meta,
        )
    )

    if report["errors"]:
        return 2, report

    report["status"] = "READY"
    report["current_runtime_preflight_passed"] = True
    return 0, report
