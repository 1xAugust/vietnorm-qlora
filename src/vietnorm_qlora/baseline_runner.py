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
from .inference import (
    SUPPORTED_PRECISIONS,
    build_generation_kwargs,
    build_quant_config,
    generate_normalization_batch,
    prepare_tokenizer_for_inference,
    resolve_generation_contract,
)
from .preflight import TRAIN_PACKAGES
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

__all__ = [
    "SUPPORTED_PRECISIONS",
    "build_generation_kwargs",
    "run_untuned_qwen_baseline",
]

_CORE_RESUME_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "peft",
    "datasets",
    "trl",
)


def _sum_opt_seconds(a: float | None, b: float | None) -> float | None:
    if a is None and b is None:
        return None
    return round(float(a or 0.0) + float(b or 0.0), 3)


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
                raise BenchmarkProtocolError(
                    f"Resumed prediction line {line_idx} is not a JSON object."
                )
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


def _verify_resume_git(existing_git: Any, current_git: dict[str, Any]) -> None:
    if not isinstance(existing_git, dict):
        raise BenchmarkProtocolError("Cannot resume baseline run: missing git provenance in manifest.")
    if (
        existing_git.get("commit_sha") != current_git.get("commit_sha")
        or existing_git.get("dirty") != current_git.get("dirty")
    ):
        raise BenchmarkProtocolError(
            "Cannot resume baseline run: source commit or dirty working-tree state changed."
        )


def _verify_resume_packages(existing_packages: Any, current_packages: dict[str, Any]) -> None:
    if not isinstance(existing_packages, dict) or not existing_packages:
        return
    for pkg, old_ver in existing_packages.items():
        if old_ver is not None and current_packages.get(pkg) != old_ver:
            raise BenchmarkProtocolError(
                f"Cannot resume baseline run: dependency {pkg!r} version mismatch "
                f"({old_ver!r} != {current_packages.get(pkg)!r})."
            )
    for pkg in _CORE_RESUME_PACKAGES:
        if current_packages.get(pkg) is not None and pkg not in existing_packages:
            if existing_packages.get(pkg) != current_packages.get(pkg):
                raise BenchmarkProtocolError(
                    f"Cannot resume baseline run: newly present dependency {pkg!r} alters environment."
                )


def _verify_partial_predictions_checksum(
    predictions_out: Path,
    existing_manifest: dict[str, Any],
) -> None:
    recorded_sha = existing_manifest.get("predictions_sha256")
    if recorded_sha is None:
        return
    if not predictions_out.is_file():
        raise BenchmarkProtocolError(
            f"Cannot resume baseline run: manifest records predictions_sha256 but {predictions_out} is missing."
        )
    actual_sha = sha256_file(predictions_out)
    if actual_sha != recorded_sha:
        raise BenchmarkProtocolError(
            "Cannot resume baseline run: partial baseline_predictions.jsonl checksum mismatch "
            f"({actual_sha} != {recorded_sha})."
        )


def _validate_resume_manifest(
    manifest_path: Path,
    *,
    benchmark_manifest_sha256: str,
    data_manifest_sha256: str,
    split: str,
    split_sha256: str,
    model_id: str,
    model_revision: str,
    precision: str,
    batch_size: int,
    generation_params: dict[str, Any],
    current_git: dict[str, Any],
    current_python: str,
) -> dict[str, Any]:
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing.get("status") == "success":
        raise FileExistsError(
            f"Baseline run already succeeded at {manifest_path}; refusing to overwrite."
        )
    checks = {
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "data_manifest_sha256": data_manifest_sha256,
        "split": split,
        "split_sha256": split_sha256,
        "precision": precision,
        "batch_size": batch_size,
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
    _verify_resume_git(existing.get("git"), current_git)
    existing_env = existing.get("environment") or {}
    if existing_env.get("python_version") != current_python:
        raise BenchmarkProtocolError(
            "Cannot resume baseline run: python_version mismatch "
            f"({existing_env.get('python_version')!r} != {current_python!r})."
        )
    return existing


def _build_prior_segment(prior: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": prior.get("run_id"),
        "status": prior.get("status"),
        "resumed_rows_before": prior.get("resumed_rows", 0),
        "predictions_sha256": prior.get("predictions_sha256"),
        "git": prior.get("git"),
        "model": prior.get("model"),
        "quantization_config": prior.get("quantization_config"),
        "environment": prior.get("environment"),
        "memory": prior.get("memory"),
        "timing": prior.get("timing"),
        "error": prior.get("error"),
    }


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
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}."
        )
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer >= 1.")

    # Verify frozen protocol and split SHA-256 BEFORE importing torch/transformers.
    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    bm_sha = _sha256_canonical(benchmark_manifest)
    ref_rows = _load_and_verify_reference_split(
        reference_split_path, benchmark_manifest, split=split
    )
    split_sha = benchmark_manifest["splits"][split]["sha256"]
    data_manifest_sha = benchmark_manifest["data_manifest"]["sha256"]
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

    resolved_repo = repo_root or Path(__file__).resolve().parents[2]
    current_git = collect_git_metadata(resolved_repo)
    current_python = sys.version.split()[0]

    prior: dict[str, Any] | None = None
    resumed_by_id: dict[str, dict[str, str]] = {}
    if resume:
        if manifest_out.is_file():
            prior = _validate_resume_manifest(
                manifest_out,
                benchmark_manifest_sha256=bm_sha,
                data_manifest_sha256=data_manifest_sha,
                split=split,
                split_sha256=split_sha,
                model_id=model_id,
                model_revision=model_revision,
                precision=precision,
                batch_size=batch_size,
                generation_params=generation_params,
                current_git=current_git,
                current_python=current_python,
            )
            _verify_partial_predictions_checksum(predictions_out, prior)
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

    pending_items: list[tuple[int, str, dict[str, str]]] = []
    for idx, r in enumerate(ref_rows):
        rid = f"{split}-{idx:05d}"
        if rid not in resumed_by_id:
            pending_items.append((idx, rid, r))

    if resume and not pending_items:
        if (
            prior is None
            or prior.get("model", {}).get("resolved_model_revision") is None
            or prior.get("quantization_config") is None
        ):
            raise BenchmarkProtocolError(
                "Found full predictions without valid prior inference provenance; refusing evaluation-only resume."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    stage = "evaluation" if not pending_items else "gpu_imports"
    torch_mod = None

    prior_mem = (prior or {}).get("memory") or {}
    peak_alloc: int | None = (
        prior_mem.get("peak_allocated_bytes")
        if isinstance(prior_mem.get("peak_allocated_bytes"), int)
        else None
    )
    peak_res: int | None = (
        prior_mem.get("peak_reserved_bytes")
        if isinstance(prior_mem.get("peak_reserved_bytes"), int)
        else None
    )
    prior_timing = (prior or {}).get("timing") or {}
    prior_model = (prior or {}).get("model") or {}
    prior_env = (prior or {}).get("environment") or {}
    resume_history = list((prior or {}).get("resume_history") or [])
    if prior is not None:
        resume_history.append(_build_prior_segment(prior))

    now_iso = utc_now_iso()
    manifest_payload: dict[str, Any] = {
        "schema_version": 2,
        "run_id": resolved_run_id,
        "baseline_name": f"qwen25_15b_untuned_{precision}",
        "status": "running",
        "resumed_from_existing": resume and prior is not None,
        "resumed_rows": len(resumed_by_id),
        "resume_history": resume_history,
        "command_sanitized": sanitize_cli_argv(command_argv),
        "git": current_git,
        "benchmark_manifest_sha256": bm_sha,
        "data_manifest_sha256": data_manifest_sha,
        "split": split,
        "split_sha256": split_sha,
        "total_split_rows": len(ref_rows),
        "model": {
            "identifier": model_id,
            "requested_revision": model_revision,
            "resolved_model_revision": prior_model.get("resolved_model_revision"),
            "tokenizer_revision": prior_model.get("tokenizer_revision"),
            "lora_adapter": None,
        },
        "precision": precision,
        "quantization_config": (prior or {}).get("quantization_config"),
        "generation_params": generation_params,
        "generation_config_raw": (prior or {}).get("generation_config_raw"),
        "generation_config_effective": (prior or {}).get("generation_config_effective"),
        "batch_size": batch_size,
        "environment": {
            "python_version": current_python,
            "packages": dict(prior_env.get("packages") or {}),
            "cuda_available": bool(prior_env.get("cuda_available", False)),
            "gpu_name": prior_env.get("gpu_name"),
            "gpu_vram_gb": prior_env.get("gpu_vram_gb"),
        },
        "memory": {
            "peak_allocated_bytes": peak_alloc,
            "peak_allocated_mb": round(peak_alloc / (1024**2), 2)
            if peak_alloc is not None
            else None,
            "peak_reserved_bytes": peak_res,
            "peak_reserved_mb": round(peak_res / (1024**2), 2)
            if peak_res is not None
            else None,
        },
        "timing": {
            "started_at": prior_timing.get("started_at") or now_iso,
            "resumed_at": now_iso if prior is not None else None,
            "ended_at": None,
            "model_load_seconds": prior_timing.get("model_load_seconds"),
            "inference_seconds": prior_timing.get("inference_seconds"),
            "eval_seconds": None,
            "total_seconds": prior_timing.get("total_seconds"),
        },
        "predictions_sha256": sha256_file(predictions_out) if predictions_out.is_file() else None,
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
            "peak_allocated_mb": round(peak_alloc / (1024**2), 2)
            if peak_alloc is not None
            else None,
            "peak_reserved_bytes": peak_res,
            "peak_reserved_mb": round(peak_res / (1024**2), 2)
            if peak_res is not None
            else None,
        }

    try:
        if pending_items:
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
            current_packages = collect_package_versions(mods)
            if prior is not None:
                _verify_resume_packages(prior_env.get("packages"), current_packages)

            manifest_payload["environment"].update(
                {
                    "packages": current_packages,
                    **collect_cuda_device_info(torch),
                }
            )
            atomic_write_json(manifest_out, manifest_payload)

            stage = "cuda_check"
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA GPU is required to run the untuned Qwen baseline.")
            reset_cuda_peak_memory(torch)

            stage = "model_load"
            t_load_0 = time.monotonic()
            quant_cfg, quant_meta = build_quant_config(precision, transformers, torch)
            manifest_payload["quantization_config"] = quant_meta

            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
            prepare_tokenizer_for_inference(tokenizer)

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

            resolved_m_rev = resolve_hf_revision(model, model_revision)
            resolved_t_rev = resolve_hf_revision(tokenizer, model_revision)
            if (
                prior_model.get("resolved_model_revision") is not None
                and resolved_m_rev != prior_model.get("resolved_model_revision")
            ):
                raise BenchmarkProtocolError(
                    "Cannot resume baseline run: resolved model revision changed "
                    f"({prior_model.get('resolved_model_revision')!r} != {resolved_m_rev!r})."
                )
            if (
                prior_model.get("tokenizer_revision") is not None
                and resolved_t_rev != prior_model.get("tokenizer_revision")
            ):
                raise BenchmarkProtocolError(
                    "Cannot resume baseline run: resolved tokenizer revision changed "
                    f"({prior_model.get('tokenizer_revision')!r} != {resolved_t_rev!r})."
                )

            raw_gen_cfg, gen_kwargs, effective_gen_cfg = resolve_generation_contract(
                generation_params, tokenizer, model=model
            )
            manifest_payload["model"]["resolved_model_revision"] = resolved_m_rev
            manifest_payload["model"]["tokenizer_revision"] = resolved_t_rev
            manifest_payload["generation_config_raw"] = raw_gen_cfg
            manifest_payload["generation_config_effective"] = effective_gen_cfg
            manifest_payload["timing"]["model_load_seconds"] = _sum_opt_seconds(
                prior_timing.get("model_load_seconds"),
                time.monotonic() - t_load_0,
            )
            atomic_write_json(manifest_out, manifest_payload)

            stage = "inference"
            t_inf_0 = time.monotonic()
            device = getattr(model, "device", "cuda")

            with predictions_out.open("a", encoding="utf-8", newline="\n") as out_f:
                for start in range(0, len(pending_items), batch_size):
                    chunk = pending_items[start : start + batch_size]
                    preds = generate_normalization_batch(
                        model,
                        tokenizer,
                        [item[2]["original"] for item in chunk],
                        gen_kwargs,
                        torch,
                        device,
                    )
                    for (_, rid, ref_row), pred_text in zip(chunk, preds):
                        rec = {
                            "id": rid,
                            "original": ref_row["original"],
                            "normalized": ref_row["normalized"],
                            "prediction": pred_text,
                        }
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
            manifest_payload["timing"]["inference_seconds"] = _sum_opt_seconds(
                prior_timing.get("inference_seconds"),
                time.monotonic() - t_inf_0,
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
        manifest_payload["timing"]["total_seconds"] = _sum_opt_seconds(
            prior_timing.get("total_seconds"),
            time.monotonic() - t0,
        )
        _update_peak()
        atomic_write_json(manifest_out, manifest_payload)
        return summary

    except KeyboardInterrupt as exc:
        _update_peak()
        manifest_payload["status"] = "interrupted"
        manifest_payload["timing"]["ended_at"] = utc_now_iso()
        manifest_payload["timing"]["total_seconds"] = _sum_opt_seconds(
            prior_timing.get("total_seconds"),
            time.monotonic() - t0,
        )
        manifest_payload["error"] = sanitize_error(exc, stage=stage)
        if predictions_out.is_file():
            manifest_payload["predictions_sha256"] = sha256_file(predictions_out)
        atomic_write_json(manifest_out, manifest_payload)
        raise
    except Exception as exc:
        _update_peak()
        manifest_payload["status"] = "failed"
        manifest_payload["timing"]["ended_at"] = utc_now_iso()
        manifest_payload["timing"]["total_seconds"] = _sum_opt_seconds(
            prior_timing.get("total_seconds"),
            time.monotonic() - t0,
        )
        manifest_payload["error"] = sanitize_error(exc, stage=stage)
        if predictions_out.is_file():
            manifest_payload["predictions_sha256"] = sha256_file(predictions_out)
        atomic_write_json(manifest_out, manifest_payload)
        raise
