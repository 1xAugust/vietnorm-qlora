"""Experimental GPU QLoRA recipe; NOT YET verified end-to-end on Colab."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.preflight import TRAIN_PACKAGES, run_preflight
from vietnorm_qlora.run_manifest import (
    RunManifestTracker,
    allocate_run_dir,
    collect_cuda_device_info,
    collect_cuda_peak_memory,
    collect_data_provenance,
    collect_package_versions,
    collect_parameter_counts,
    reset_cuda_peak_memory,
    resolve_hf_revision,
)
from vietnorm_qlora.training_gate import TrainingDataError, check_training_data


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
        help="Optional unique run identifier (creates a dedicated subdirectory under --out)",
    )
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument(
        "--preflight",
        action="store_true",
        help="Run offline data-gate, package/API, CUDA and disk checks without downloading model",
    )
    args = p.parse_args(argv)

    train_path, validation_path = Path(args.train), Path(args.validation)
    if args.preflight:
        code, report = run_preflight(
            train_path,
            validation_path,
            manifest_path=args.manifest,
            out_dir=Path(args.out),
            model_id=args.model,
            model_revision=args.model_revision,
        )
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

    # Must stay before the GPU imports: unaudited data never reaches model loading.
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

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    resolved_manifest_path = args.manifest or (train_path.parent / "manifest.json")
    try:
        run_id, run_dir = allocate_run_dir(Path(args.out), args.run_id)
    except (FileExistsError, ValueError) as e:
        print(f"Refusing to overwrite or reuse run directory: {e}", file=sys.stderr)
        return 2

    loaded_modules = {"torch": torch, "datasets": sys.modules.get("datasets"), "peft": sys.modules.get("peft"), "trl": sys.modules.get("trl"), "transformers": sys.modules.get("transformers")}
    for pkg in TRAIN_PACKAGES:
        if loaded_modules.get(pkg) is None:
            try:
                loaded_modules[pkg] = importlib.import_module(pkg)
            except ImportError:
                pass

    hyperparameters = {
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
        "report_to": "none",
        "seed": 42,
    }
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
        command_argv=list(argv) if argv is not None else sys.argv[1:],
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
            "packages": collect_package_versions(loaded_modules),
            **collect_cuda_device_info(torch),
        },
    )

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this 4-bit training recipe")

        # Absolute paths, so the loader cannot read them as URLs.
        dataset = load_dataset(
            "json",
            data_files={
                "train": str(train_path.absolute()),
                "validation": str(validation_path.absolute()),
            },
        )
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

        lora = LoraConfig(**lora_meta)
        train_cfg = SFTConfig(
            output_dir=str(run_dir),
            **hyperparameters,
        )
        trainer = SFTTrainer(
            model=model,
            args=train_cfg,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            processing_class=tokenizer,
            peft_config=lora,
        )
        tracked_model = getattr(trainer, "model", model)
        tracker.update_model_and_params(
            resolved_model_revision=resolve_hf_revision(model, args.model_revision),
            tokenizer_revision=resolve_hf_revision(tokenizer, args.model_revision),
            parameter_counts=collect_parameter_counts(tracked_model),
        )
        reset_cuda_peak_memory(torch)
        trainer.train()
        tracker.update_model_and_params(
            resolved_model_revision=tracker.payload["model"]["resolved_model_revision"],
            tokenizer_revision=tracker.payload["model"]["tokenizer_revision"],
            parameter_counts=collect_parameter_counts(getattr(trainer, "model", tracked_model)),
        )
        trainer.save_model(str(run_dir))
        tokenizer.save_pretrained(str(run_dir))
        tracker.finalize(status="success", memory=collect_cuda_peak_memory(torch))
    except KeyboardInterrupt as exc:
        tracker.finalize(status="interrupted", memory=collect_cuda_peak_memory(torch), error=exc)
        raise
    except Exception as exc:
        tracker.finalize(status="failed", memory=collect_cuda_peak_memory(torch), error=exc)
        raise

    print("Saved adapter and run_manifest.json to", run_dir)
    print("Next: evaluate on the held-out test set with fixed generation parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
