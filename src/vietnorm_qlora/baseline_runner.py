"""Untuned Qwen2.5-1.5B-Instruct baseline inference runner under frozen benchmark protocol (Issue #12)."""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .audit import sha256_file
from .benchmark_protocol import (
    BenchmarkProtocolError,
    _canonical_json_bytes,
    _load_and_verify_frozen_manifest,
    _load_and_verify_reference_split,
    _sha256_canonical,
    evaluate_against_protocol,
)
from .preflight import TRAIN_PACKAGES
from .prompt import SYSTEM_INSTRUCTION
from .run_manifest import (
    atomic_write_json,
    collect_cuda_device_info,
    collect_git_metadata,
    collect_package_versions,
    generate_run_id,
    read_cuda_peak_pair,
    reset_cuda_peak_memory,
    resolve_hf_revision,
    sanitize_cli_argv,
    sanitize_error,
    utc_now_iso,
)

SUPPORTED_PRECISIONS = ("nf4", "fp16")


def build_generation_kwargs(
    generation_params: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """Translate locked benchmark generation_params into Transformers model.generate kwargs."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(generation_params["max_new_tokens"]),
        "do_sample": bool(generation_params["do_sample"]),
        "num_beams": int(generation_params["num_beams"]),
        "repetition_penalty": float(generation_params["repetition_penalty"]),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
    }
    if kwargs["do_sample"]:
        if generation_params.get("temperature") is not None:
            kwargs["temperature"] = float(generation_params["temperature"])
        if generation_params.get("top_p") is not None:
            kwargs["top_p"] = float(generation_params["top_p"])
    return kwargs


def _validate_resumed_predictions(
    predictions_path: Path,
    ref_rows: list[dict[str, str]],
    *,
    split: str,
) -> dict[str, dict[str, str]]:
    """Load and verify partially written predictions for safe non-duplicating resume."""
    expected_by_id = {f"{split}-{idx:05d}": row for idx, row in enumerate(ref_rows)}
    seen: dict[str, dict[str, str]] = {}
    if not predictions_path.is_file():
        return seen
    with predictions_path.open("r", encoding="utf-8") as f:
        for line_idx, raw_line in enumerate(f):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError:
                raise BenchmarkProtocolError(
                    f"Corrupted JSON line {line_idx} in resumed predictions file: {predictions_path}"
                ) from None
            if not isinstance(row, dict):
                raise BenchmarkProtocolError(f"Resumed prediction line {line_idx} is not a JSON object.")
            for key in ("id", "original", "normalized", "prediction"):
                if key not in row or type(row[key]) is not str:
                    raise BenchmarkProtocolError(
                        f"Resumed prediction line {line_idx} missing string field {key!r}."
                    )
            rid = row["id"]
            if rid in seen:
                raise BenchmarkProtocolError(f"Duplicate prediction id {rid!r} in resumed file.")
            if rid not in expected_by_id:
                raise BenchmarkProtocolError(
                    f"Unexpected prediction id {rid!r} in resumed file outside split {split!r}."
                )
            ref = expected_by_id[rid]
            if row["original"] != ref["original"] or row["normalized"] != ref["normalized"]:
                raise BenchmarkProtocolError(
                    f"Resumed prediction id {rid!r} source/gold mismatches locked reference split."
                )
            seen[rid] = {
                "id": rid,
                "original": row["original"],
                "normalized": row["normalized"],
                "prediction": row["prediction"],
            }
    return seen


def _validate_resume_manifest(
    manifest_path: Path,
    *,
    benchmark_manifest_sha256: str,
    split: str,
    split_sha256: str,
    model_id: str,
    model_revision: str,
    precision: str,
    generation_params: dict[str, Any],
) -> dict[str, Any]:
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing.get("status") == "success":
        raise FileExistsError(f"Baseline run already succeeded at {manifest_path}; refusing to overwrite.")
    checks = {
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "split": split,
        "split_sha256": split_sha256,
        "precision": precision,
        "generation_params": generation_params,
    }
    for k, expected in checks.items():
        if existing.get(k) != expected:
            raise BenchmarkProtocolError(
                f"Cannot resume baseline run: {k!r} mismatches existing manifest."
            )
    model_meta = existing.get("model", {})
    if (
        model_meta.get("identifier") != model_id
        or model_meta.get("requested_revision") != model_revision
    ):
        raise BenchmarkProtocolError("Cannot resume baseline run: base model/revision mismatch.")
    return existing


def _build_quant_config(precision: str, transformers_mod: Any, torch_mod: Any) -> tuple[Any, dict[str, Any]]:
    if precision == "nf4":
        bnb_cls = transformers_mod.BitsAndBytesConfig
        cfg = bnb_cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.float16,
        )
        meta = {
            "precision": "nf4",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
            "matches_qlora_base_quantization": True,
        }
        return cfg, meta
    if precision == "fp16":
        meta = {
            "precision": "fp16",
            "load_in_4bit": False,
            "torch_dtype": "float16",
            "matches_qlora_base_quantization": False,
        }
        return None, meta
    raise ValueError(f"Unsupported baseline precision {precision!r}; choose from {SUPPORTED_PRECISIONS}.")


def _no_grad_context(torch_mod: Any):
    ctx_fn = getattr(torch_mod, "no_grad", None)
    if callable(ctx_fn):
        return ctx_fn()
    from contextlib import nullcontext

    return nullcontext()


def run_untuned_qwen_baseline(
    *,
    benchmark_manifest_path: Path,
    reference_split_path: Path,
    output_dir: Path,
    split: str = "test",
    precision: str = "nf4",
    batch_size: int = 4,
    resume: bool = False,
    run_id: str | None = None,
    repo_root: Path | None = None,
    command_argv: Sequence[str] = (),
) -> dict[str, Any]:
    """Run deterministic untuned base-model inference under frozen benchmark contract."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Unsupported split {split!r}; expected 'dev' or 'test'.")
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer >= 1.")

    # Verify frozen protocol and split SHA-256 BEFORE importing torch/transformers.
    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    bm_sha = _sha256_canonical(benchmark_manifest)
    ref_rows = _load_and_verify_reference_split(
        reference_split_path, benchmark_manifest, split=split
    )
    split_sha = benchmark_manifest["splits"][split]["sha256"]
    model_id = benchmark_manifest["base_model"]["identifier"]
    model_revision = benchmark_manifest["base_model"]["revision"]
    generation_params = benchmark_manifest["generation_params"]

    predictions_out = output_dir / "baseline_predictions.jsonl"
    manifest_out = output_dir / "baseline_run_manifest.json"
    summary_out = output_dir / "baseline_summary.json"

    if output_dir.is_symlink():
        raise FileExistsError(f"Output path cannot be a symlink: {output_dir}")
    if summary_out.exists():
        raise FileExistsError(
            f"Completed baseline summary already exists at {summary_out}; refusing to overwrite."
        )

    resumed_by_id: dict[str, dict[str, str]] = {}
    if resume:
        if manifest_out.is_file():
            prior = _validate_resume_manifest(
                manifest_out,
                benchmark_manifest_sha256=bm_sha,
                split=split,
                split_sha256=split_sha,
                model_id=model_id,
                model_revision=model_revision,
                precision=precision,
                generation_params=generation_params,
            )
            resolved_run_id = str(prior.get("run_id") or run_id or generate_run_id())
        else:
            if predictions_out.exists():
                raise FileExistsError(
                    f"Found predictions without baseline_run_manifest.json at {output_dir}; cannot verify resume provenance."
                )
            resolved_run_id = run_id or generate_run_id()
        resumed_by_id = _validate_resumed_predictions(predictions_out, ref_rows, split=split)
    else:
        if predictions_out.exists() or manifest_out.exists() or summary_out.exists():
            raise FileExistsError(
                f"Existing baseline artifacts found in {output_dir}; pass --resume or use a new output directory."
            )
        resolved_run_id = run_id or generate_run_id()

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    stage = "gpu_imports"
    resolved_repo = repo_root or Path(__file__).resolve().parents[2]
    torch_mod = None
    peak_alloc: int | None = None
    peak_res: int | None = None

    manifest_payload: dict[str, Any] = {
        "schema_version": 1,
        "run_id": resolved_run_id,
        "baseline_name": f"qwen25_15b_untuned_{precision}",
        "status": "running",
        "resumed_from_existing": resume and len(resumed_by_id) > 0,
        "resumed_rows": len(resumed_by_id),
        "command_sanitized": sanitize_cli_argv(command_argv),
        "git": collect_git_metadata(resolved_repo),
        "benchmark_manifest_sha256": bm_sha,
        "data_manifest_sha256": benchmark_manifest["data_manifest"]["sha256"],
        "split": split,
        "split_sha256": split_sha,
        "total_split_rows": len(ref_rows),
        "model": {
            "identifier": model_id,
            "requested_revision": model_revision,
            "resolved_model_revision": None,
            "tokenizer_revision": None,
            "lora_adapter": None,
        },
        "precision": precision,
        "quantization_config": None,
        "generation_params": generation_params,
        "batch_size": batch_size,
        "environment": {
            "python_version": sys.version.split()[0],
            "packages": {},
            "cuda_available": False,
            "gpu_name": None,
            "gpu_vram_gb": None,
        },
        "memory": {
            "peak_allocated_bytes": None,
            "peak_allocated_mb": None,
            "peak_reserved_bytes": None,
            "peak_reserved_mb": None,
        },
        "timing": {
            "started_at": utc_now_iso(),
            "ended_at": None,
            "model_load_seconds": None,
            "inference_seconds": None,
            "eval_seconds": None,
            "total_seconds": None,
        },
        "predictions_sha256": None,
        "summary_sha256": None,
        "error": None,
    }
    atomic_write_json(manifest_out, manifest_payload)

    def _update_peak() -> None:
        nonlocal peak_alloc, peak_res
        if torch_mod is not None:
            cur_a, cur_r = read_cuda_peak_pair(torch_mod)
            if cur_a is not None:
                peak_alloc = max(peak_alloc or 0, cur_a)
            if cur_r is not None:
                peak_res = max(peak_res or 0, cur_r)
        manifest_payload["memory"] = {
            "peak_allocated_bytes": peak_alloc,
            "peak_allocated_mb": round(peak_alloc / (1024**2), 2) if peak_alloc is not None else None,
            "peak_reserved_bytes": peak_res,
            "peak_reserved_mb": round(peak_res / (1024**2), 2) if peak_res is not None else None,
        }

    try:
        import importlib
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_mod = torch
        mods = {
            "torch": torch,
            "transformers": transformers,
        }
        for pkg in TRAIN_PACKAGES:
            if pkg not in mods:
                try:
                    mods[pkg] = importlib.import_module(pkg)
                except ImportError:
                    pass
        manifest_payload["environment"].update(
            {
                "packages": collect_package_versions(mods),
                **collect_cuda_device_info(torch),
            }
        )
        atomic_write_json(manifest_out, manifest_payload)

        stage = "cuda_check"
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to run the untuned Qwen baseline.")
        reset_cuda_peak_memory(torch)

        pending_items: list[tuple[int, str, dict[str, str]]] = []
        for idx, r in enumerate(ref_rows):
            rid = f"{split}-{idx:05d}"
            if rid not in resumed_by_id:
                pending_items.append((idx, rid, r))

        if pending_items:
            stage = "model_load"
            t_load_0 = time.monotonic()
            quant_cfg, quant_meta = _build_quant_config(precision, transformers, torch)
            manifest_payload["quantization_config"] = quant_meta

            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
            if getattr(tokenizer, "pad_token", None) is None:
                tokenizer.pad_token = tokenizer.eos_token
            if hasattr(tokenizer, "padding_side"):
                tokenizer.padding_side = "left"

            load_kwargs: dict[str, Any] = {
                "revision": model_revision,
                "device_map": "auto",
            }
            if quant_cfg is not None:
                load_kwargs["quantization_config"] = quant_cfg
            else:
                load_kwargs["torch_dtype"] = torch.float16

            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            eval_fn = getattr(model, "eval", None)
            if callable(eval_fn):
                eval_fn()

            manifest_payload["model"]["resolved_model_revision"] = resolve_hf_revision(
                model, model_revision
            )
            manifest_payload["model"]["tokenizer_revision"] = resolve_hf_revision(
                tokenizer, model_revision
            )
            manifest_payload["timing"]["model_load_seconds"] = round(
                time.monotonic() - t_load_0, 3
            )
            atomic_write_json(manifest_out, manifest_payload)

            stage = "inference"
            t_inf_0 = time.monotonic()
            gen_kwargs = build_generation_kwargs(generation_params, tokenizer)
            device = getattr(model, "device", "cuda")

            with predictions_out.open("a", encoding="utf-8", newline="\n") as out_f:
                for start in range(0, len(pending_items), batch_size):
                    chunk = pending_items[start : start + batch_size]
                    prompts = [
                        tokenizer.apply_chat_template(
                            [
                                {"role": "system", "content": SYSTEM_INSTRUCTION},
                                {"role": "user", "content": item[2]["original"]},
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for item in chunk
                    ]
                    enc = tokenizer(prompts, return_tensors="pt", padding=True)
                    if hasattr(enc, "to"):
                        enc = enc.to(device)
                    input_ids = enc["input_ids"]
                    prompt_len = (
                        input_ids.shape[-1]
                        if hasattr(input_ids, "shape")
                        else len(input_ids[0])
                    )
                    with _no_grad_context(torch):
                        out_ids = model.generate(**enc, **gen_kwargs)

                    for row_pos, (_, rid, ref_row) in enumerate(chunk):
                        seq = out_ids[row_pos]
                        gen_tokens = seq[prompt_len:]
                        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                        rec = {
                            "id": rid,
                            "original": ref_row["original"],
                            "normalized": ref_row["normalized"],
                            "prediction": str(decoded).strip(),
                        }
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
            manifest_payload["timing"]["inference_seconds"] = round(
                time.monotonic() - t_inf_0, 3
            )
            _update_peak()

        stage = "evaluation"
        t_eval_0 = time.monotonic()
        all_rows: list[Any] = []
        with predictions_out.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    all_rows.append(json.loads(stripped))

        preds_sha = sha256_file(predictions_out)
        summary = evaluate_against_protocol(
            all_rows,
            ref_rows,
            benchmark_manifest,
            split=split,
            predictions_sha256=preds_sha,
            baseline_name=f"qwen25_15b_untuned_{precision}",
        )
        summary_bytes = _canonical_json_bytes(summary)
        summary_out.write_bytes(summary_bytes)
        manifest_payload["timing"]["eval_seconds"] = round(time.monotonic() - t_eval_0, 3)
        manifest_payload["predictions_sha256"] = preds_sha
        manifest_payload["summary_sha256"] = sha256_file(summary_out)
        manifest_payload["status"] = "success"
        manifest_payload["timing"]["ended_at"] = utc_now_iso()
        manifest_payload["timing"]["total_seconds"] = round(time.monotonic() - t0, 3)
        _update_peak()
        atomic_write_json(manifest_out, manifest_payload)
        return summary

    except KeyboardInterrupt as exc:
        _update_peak()
        manifest_payload["status"] = "interrupted"
        manifest_payload["timing"]["ended_at"] = utc_now_iso()
        manifest_payload["timing"]["total_seconds"] = round(time.monotonic() - t0, 3)
        manifest_payload["error"] = sanitize_error(exc, stage=stage)
        if predictions_out.is_file():
            manifest_payload["predictions_sha256"] = sha256_file(predictions_out)
        atomic_write_json(manifest_out, manifest_payload)
        raise
    except Exception as exc:
        _update_peak()
        manifest_payload["status"] = "failed"
        manifest_payload["timing"]["ended_at"] = utc_now_iso()
        manifest_payload["timing"]["total_seconds"] = round(time.monotonic() - t0, 3)
        manifest_payload["error"] = sanitize_error(exc, stage=stage)
        if predictions_out.is_file():
            manifest_payload["predictions_sha256"] = sha256_file(predictions_out)
        atomic_write_json(manifest_out, manifest_payload)
        raise
