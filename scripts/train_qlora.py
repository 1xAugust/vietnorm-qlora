"""Experimental GPU QLoRA recipe; NOT YET verified end-to-end on Colab."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vietnorm_qlora.preflight import run_preflight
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

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    )
    train_cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        fp16=True,
        bf16=False,
        max_length=512,
        completion_only_loss=True,
        gradient_checkpointing=True,
        save_strategy="epoch",
        eval_strategy="epoch",
        logging_steps=10,
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=train_cfg,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("Saved adapter to", args.out)
    print("Next: evaluate on the held-out test set with fixed generation parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
