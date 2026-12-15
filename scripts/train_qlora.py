"""Experimental GPU QLoRA recipe; NOT YET verified end-to-end on Colab."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.dtype_guard import ensure_fp16_compatible_trainable_dtypes
from vietnorm_qlora.preflight import TRAIN_PACKAGES, run_preflight
from vietnorm_qlora.run_manifest import (
    RunManifestTracker,
    allocate_run_dir,
    build_memory_summary,
    collect_cuda_device_info,
    collect_data_provenance,
    collect_package_versions,
    collect_parameter_counts,
    read_cuda_peak_pair,
    reset_cuda_peak_memory,
    resolve_hf_revision,
    sanitize_cli_argv,
    select_best_dev_checkpoint,
    write_exclusive_json,
)
from vietnorm_qlora.training_gate import TrainingDataError, check_training_data


def _as_finite_float(val: object) -> tuple[float | None, bool]:
    """Return (float_val, True) if finite int/float; (None, False) if invalid or NaN/Inf; (None, True) if None."""
    if val is None:
        return None, True
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None, False
    fval = float(val)
    if not math.isfinite(fval):
        return None, False
    return fval, True


def _log_history_losses_finite(trainer: object) -> bool:
    """Inspect trainer.state.log_history so filtered/intermediate NaN/Inf losses are caught."""
    history = getattr(getattr(trainer, "state", None), "log_history", None)
    if not isinstance(history, list):
        return True
    for entry in history:
        if not isinstance(entry, dict):
            continue
        for key in ("loss", "train_loss", "eval_loss"):
            if key in entry:
                _, ok = _as_finite_float(entry[key])
                if not ok:
                    return False
    return True


def _max_opt(a: int | None, b: int | None) -> int | None:
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument(
        "--model-revision",
        help="Optional Hugging Face model commit SHA to pin base model and tokenizer",
    )
    p.add_argument("--train", required=True, help="Audited train split (local JSONL file)")
    p.add_argument("--validation", required=True, help="Audited dev split (local JSONL file)")
    p.add_argument(
        "--manifest",
        type=Path,
        help="Manifest with a PASS audit of both files (default: manifest.json next to --train)",
    )
    p.add_argument("--out", default="outputs/qwen15b-qlora")
    p.add_argument(
        "--run-id",
        help="Optional unique run identifier (exclusively creates a subdirectory under --out)",
    )
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional optimizer step limit for smoke tests (-1 disables and preserves epoch defaults)",
    )
    p.add_argument(
        "--preflight",
        action="store_true",
        help="Run offline data-gate, package/API, CUDA and disk checks without downloading model",
    )
    p.add_argument(
        "--preflight-out",
        type=Path,
        help="Optional new JSON file path to persist sanitized --preflight results (never overwrites)",
    )
    args = p.parse_args(argv)
    if args.max_steps != -1 and args.max_steps < 1:
        p.error("--max-steps must be -1 (disabled) or a positive integer >= 1")

    train_path, validation_path = Path(args.train), Path(args.validation)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]

    if args.preflight:
        code, report = run_preflight(
            train_path,
            validation_path,
            manifest_path=args.manifest,
            out_dir=Path(args.out),
            model_id=args.model,
            model_revision=args.model_revision,
        )
        if args.preflight_out is not None:
            report_to_save = {
                **report,
                "command_sanitized": sanitize_cli_argv(raw_argv),
            }
            try:
                write_exclusive_json(args.preflight_out, report_to_save)
            except (FileExistsError, OSError) as exc:
                print(f"Refusing to write --preflight-out: {exc}", file=sys.stderr)
                return 2
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if code != 0:
            for err in report["errors"]:
                print(f"Preflight error: {err}", file=sys.stderr)
            if report.get("data_gate") == "FAIL":
                print(
                    "Audit the files first: python scripts/audit_data.py --data-dir <dir> "
                    "--update-manifest (it must report PASS)",
                    file=sys.stderr,
                )
        return code

    # Must stay before the GPU imports: unaudited data never reaches model loading or output dirs.
    try:
        check_training_data(train_path, validation_path, args.manifest)
    except TrainingDataError as e:
        print(f"Refusing to train: {e}", file=sys.stderr)
        print(
            "Audit the files first: python scripts/audit_data.py --data-dir <dir> "
            "--update-manifest (it must report PASS)",
            file=sys.stderr,
        )
        return 2

    resolved_manifest_path = args.manifest or (train_path.parent / "manifest.json")
    try:
        run_id, run_dir = allocate_run_dir(Path(args.out), args.run_id)
    except (FileExistsError, ValueError) as e:
        print(f"Refusing to overwrite or reuse run directory: {e}", file=sys.stderr)
        return 2

    hyperparameters: dict[str, object] = {
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1e-4,
        "fp16": True,
        "bf16": False,
        "max_length": 512,
        "completion_only_loss": True,
        "gradient_checkpointing": True,
        "save_strategy": "epoch",
        "eval_strategy": "epoch",
        "logging_steps": 10,
        "max_steps": args.max_steps,
        "report_to": "none",
        "seed": 42,
    }
    if args.max_steps > 0:
        # Disable HF nan/inf filtering in smoke mode so non-finite step losses cannot be masked.
        hyperparameters["logging_nan_inf_filter"] = False
    quant_meta = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "float16",
    }
    lora_meta = {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    tracker = RunManifestTracker(
        run_id=run_id,
        run_dir=run_dir,
        repo_root=Path(__file__).resolve().parents[1],
        command_argv=raw_argv,
        model_id=args.model,
        model_revision=args.model_revision,
        data_provenance=collect_data_provenance(
            train_path, validation_path, resolved_manifest_path
        ),
        seed=hyperparameters["seed"],
        hyperparameters=hyperparameters,
        quantization_config=quant_meta,
        lora_config=lora_meta,
        environment={
            "packages": {},
            "cuda_available": False,
            "gpu_name": None,
            "gpu_vram_gb": None,
        },
        smoke_run=args.max_steps > 0,
    )

    torch_mod = None
    run_alloc_peak: int | None = None
    run_res_peak: int | None = None
    train_alloc_peak: int | None = None
    train_res_peak: int | None = None

    def _current_memory() -> dict[str, int | float | None]:
        nonlocal run_alloc_peak, run_res_peak
        if torch_mod is not None:
            cur_a, cur_r = read_cuda_peak_pair(torch_mod)
            run_alloc_peak = _max_opt(run_alloc_peak, cur_a)
            run_res_peak = _max_opt(run_res_peak, cur_r)
        return build_memory_summary(
            run_alloc_bytes=run_alloc_peak,
            run_res_bytes=run_res_peak,
            train_alloc_bytes=train_alloc_peak,
            train_res_bytes=train_res_peak,
        )

    try:
        tracker.stage = "gpu_imports"
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig
        from trl import SFTConfig, SFTTrainer

        torch_mod = torch
        loaded_modules: dict[str, object] = {
            "torch": torch,
            "datasets": load_dataset.__module__.split(".")[0] and sys.modules.get("datasets"),
            "peft": sys.modules.get("peft"),
            "trl": sys.modules.get("trl"),
            "transformers": sys.modules.get("transformers"),
        }
        for pkg in TRAIN_PACKAGES:
            if loaded_modules.get(pkg) is None:
                try:
                    loaded_modules[pkg] = importlib.import_module(pkg)
                except ImportError:
                    pass
        tracker.update_environment(
            {
                "packages": collect_package_versions(loaded_modules),
                **collect_cuda_device_info(torch),
            }
        )

        tracker.stage = "cuda_check"
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this 4-bit training recipe")

        reset_cuda_peak_memory(torch)

        tracker.stage = "dataset_load"
        # Absolute paths, so the loader cannot read them as URLs.
        dataset = load_dataset(
            "json",
            data_files={
                "train": str(train_path.absolute()),
                "validation": str(validation_path.absolute()),
            },
        )

        tracker.stage = "model_load"
        t_load_0 = time.monotonic()
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        rev_kwargs = {"revision": args.model_revision} if args.model_revision else {}
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=cfg, device_map="auto", **rev_kwargs
        )
        model.config.use_cache = False
        tokenizer = AutoTokenizer.from_pretrained(args.model, **rev_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        sft_kwargs = dict(hyperparameters)
        if args.max_steps == -1:
            sft_kwargs.pop("max_steps", None)
            sft_kwargs.pop("logging_nan_inf_filter", None)
        lora = LoraConfig(**lora_meta)
        train_cfg = SFTConfig(
            output_dir=str(run_dir),
            **sft_kwargs,
        )
        trainer = SFTTrainer(
            model=model,
            args=train_cfg,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            processing_class=tokenizer,
            peft_config=lora,
        )
        tracker.set_stage_timing("model_load_seconds", time.monotonic() - t_load_0)
        tracked_model = getattr(trainer, "model", model)
        tracker.stage = "adapter_dtype_check"
        if getattr(trainer, "optimizer", None) is not None:
            raise RuntimeError(
                "Optimizer already initialized before trainable adapter dtype verification."
            )
        dtype_summary = ensure_fp16_compatible_trainable_dtypes(
            tracked_model,
            torch,
            fp16=bool(hyperparameters["fp16"]),
            bf16=bool(hyperparameters["bf16"]),
        )
        tracker.update_model_and_params(
            resolved_model_revision=resolve_hf_revision(model, args.model_revision),
            tokenizer_revision=resolve_hf_revision(tokenizer, args.model_revision),
            parameter_counts=collect_parameter_counts(tracked_model),
            parameter_dtypes=dtype_summary,
        )

        pre_a, pre_r = read_cuda_peak_pair(torch)
        run_alloc_peak = _max_opt(run_alloc_peak, pre_a)
        run_res_peak = _max_opt(run_res_peak, pre_r)
        reset_cuda_peak_memory(torch)

        tracker.stage = "training"
        t_train_0 = time.monotonic()
        train_result = trainer.train()
        tracker.set_stage_timing("train_seconds", time.monotonic() - t_train_0)
        train_alloc_peak, train_res_peak = read_cuda_peak_pair(torch)
        run_alloc_peak = _max_opt(run_alloc_peak, train_alloc_peak)
        run_res_peak = _max_opt(run_res_peak, train_res_peak)

        raw_steps = getattr(train_result, "global_step", None)
        if raw_steps is None:
            raw_steps = getattr(getattr(trainer, "state", None), "global_step", None)
        actual_steps = (
            raw_steps if isinstance(raw_steps, int) and not isinstance(raw_steps, bool) else None
        )
        raw_train_loss = getattr(train_result, "training_loss", None)
        if raw_train_loss is None and isinstance(getattr(train_result, "metrics", None), dict):
            raw_train_loss = train_result.metrics.get("train_loss")

        raw_eval_loss: object = None
        ckpt_selection: dict[str, object] | None = None
        if args.max_steps > 0:
            if not callable(getattr(trainer, "evaluate", None)):
                raise RuntimeError("Smoke run with --max-steps requires trainer.evaluate() on dev.")
            tracker.stage = "evaluation"
            t_eval_0 = time.monotonic()
            eval_metrics = trainer.evaluate()
            tracker.set_stage_timing("eval_seconds", time.monotonic() - t_eval_0)
            if isinstance(eval_metrics, dict) and "eval_loss" in eval_metrics:
                raw_eval_loss = eval_metrics["eval_loss"]
        else:
            ckpt_selection = select_best_dev_checkpoint(
                getattr(getattr(trainer, "state", None), "log_history", None),
                run_dir,
            )
            if ckpt_selection is not None:
                raw_eval_loss = ckpt_selection["selected_eval_loss"]

        train_loss_f, train_loss_ok = _as_finite_float(raw_train_loss)
        eval_loss_f, eval_loss_ok = _as_finite_float(raw_eval_loss)
        history_ok = _log_history_losses_finite(trainer)

        if args.max_steps > 0:
            losses_finite: bool | None = (
                train_loss_ok
                and eval_loss_ok
                and history_ok
                and train_loss_f is not None
                and eval_loss_f is not None
            )
        else:
            seen_any = (
                train_loss_f is not None
                or eval_loss_f is not None
                or not train_loss_ok
                or not eval_loss_ok
                or not history_ok
            )
            losses_finite = (train_loss_ok and eval_loss_ok and history_ok) if seen_any else None

        tracker.set_training_metrics(
            actual_steps=actual_steps,
            train_loss=train_loss_f,
            eval_loss=eval_loss_f,
            losses_finite=losses_finite,
        )
        if ckpt_selection is not None:
            tracker.set_checkpoint_selection(ckpt_selection)
        if args.max_steps > 0:
            if actual_steps != args.max_steps:
                raise RuntimeError(
                    f"Smoke run expected actual_steps={args.max_steps}, got {raw_steps!r}."
                )
            if not losses_finite:
                raise RuntimeError(
                    "Smoke run requires finite numeric train_loss, eval_loss, and log_history losses."
                )
        elif losses_finite is False:
            raise RuntimeError("Non-finite loss (NaN or Inf) detected during training.")

        tracker.stage = "save_artifacts"
        tracker.update_model_and_params(
            resolved_model_revision=tracker.payload["model"]["resolved_model_revision"],
            tokenizer_revision=tracker.payload["model"]["tokenizer_revision"],
            parameter_counts=collect_parameter_counts(getattr(trainer, "model", tracked_model)),
        )
        t_save_0 = time.monotonic()
        trainer.save_model(str(run_dir))
        tokenizer.save_pretrained(str(run_dir))
        tracker.set_stage_timing("save_seconds", time.monotonic() - t_save_0)
        tracker.finalize(status="success", memory=_current_memory())
    except KeyboardInterrupt as exc:
        tracker.finalize(status="interrupted", memory=_current_memory(), error=exc)
        raise
    except Exception as exc:
        tracker.finalize(status="failed", memory=_current_memory(), error=exc)
        raise

    print("Saved adapter and run_manifest.json to", run_dir)
    print("Next: evaluate on the held-out test set with fixed generation parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
