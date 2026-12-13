"""CPU-safe preflight checks for QLoRA training without downloading models or datasets."""
from __future__ import annotations

import importlib
import inspect
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .training_gate import TrainingDataError, check_training_data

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


def inspect_sequence_truncation_risk(
    train_path: Path,
    validation_path: Path,
    *,
    max_length: int = 512,
    completion_only_loss: bool = True,
) -> dict[str, Any]:
    """Estimate truncation risk using local JSONL lengths without loading a tokenizer."""
    stats: dict[str, Any] = {
        "max_length": max_length,
        "completion_only_loss": completion_only_loss,
        "splits": {},
        "at_risk_total": 0,
        "warnings": [],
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
    report: dict[str, Any] = {
        "status": "FAIL",
        "verified_on_colab_t4": False,
        "model_id": model_id,
        "model_revision": model_revision,
        "data_gate": "pending",
        "truncation_risk": None,
        "packages": {},
        "missing_packages": [],
        "api_errors": [],
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "disk_free_gb": None,
        "errors": [],
    }

    try:
        check_training_data(train_path, validation_path, manifest_path)
        report["data_gate"] = "PASS"
    except TrainingDataError as e:
        report["data_gate"] = "FAIL"
        report["errors"].append(f"Data gate refused: {e}")
        return 2, report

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

    if report["errors"]:
        return 2, report

    report["status"] = "READY"
    return 0, report
