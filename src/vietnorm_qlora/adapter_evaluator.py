"""Controlled QLoRA adapter evaluation and raw-free error bucket summary (Issue #15)."""
from __future__ import annotations

import gc
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .audit import sha256_file
from .baseline_runner import (
    _build_prior_segment,
    _sum_opt_seconds,
    _validate_resumed_predictions,
    _verify_partial_predictions_checksum,
    _verify_resume_git,
    _verify_resume_packages,
)
from .benchmark_protocol import (
    BenchmarkProtocolError,
    _canonical_json_bytes,
    _load_and_verify_frozen_manifest,
    _load_and_verify_reference_split,
    _sha256_canonical,
    evaluate_against_protocol,
    validate_predictions_against_split,
)
from .evaluation import edit_distance
from .inference import (
    SUPPORTED_PRECISIONS,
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

SUPPORTED_SUBSET_SIZES = (1000, 3000, 5000)


def _norm_char_sim(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return 1.0 - (edit_distance(a, b) / denom)


def verify_adapter_provenance(
    adapter_dir: Path,
    *,
    subset_size: int,
    benchmark_manifest: dict[str, Any],
    expected_adapter_sha256: str | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Verify selected adapter directory, hashes, and Issue #14 registry lock before GPU loads."""
    if subset_size not in SUPPORTED_SUBSET_SIZES:
        raise ValueError(
            f"Unsupported subset_size {subset_size!r}; expected one of {SUPPORTED_SUBSET_SIZES}."
        )
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")
    st_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not st_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(
            f"Adapter directory {adapter_dir} must contain adapter_model.safetensors and adapter_config.json."
        )

    st_sha = sha256_file(st_path)
    cfg_sha = sha256_file(cfg_path)
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_model_id = benchmark_manifest["base_model"]["identifier"]
    cfg_base = adapter_cfg.get("base_model_name_or_path")
    if isinstance(cfg_base, str) and cfg_base != base_model_id:
        raise BenchmarkProtocolError(
            f"Adapter base_model_name_or_path {cfg_base!r} mismatches locked {base_model_id!r}."
        )
    cfg_peft_type = adapter_cfg.get("peft_type")
    if cfg_peft_type is not None and cfg_peft_type != "LORA":
        raise BenchmarkProtocolError(
            f"Adapter peft_type {cfg_peft_type!r} mismatches expected 'LORA'."
        )
    cfg_r = adapter_cfg.get("r")
    if cfg_r is not None and cfg_r != 16:
        raise BenchmarkProtocolError(
            f"Adapter LoRA rank r={cfg_r!r} mismatches locked Experiment #14 r=16."
        )
    cfg_alpha = adapter_cfg.get("lora_alpha")
    if cfg_alpha is not None and cfg_alpha != 32:
        raise BenchmarkProtocolError(
            f"Adapter lora_alpha={cfg_alpha!r} mismatches locked Experiment #14 lora_alpha=32."
        )

    if expected_adapter_sha256 is not None:
        if st_sha.lower() != expected_adapter_sha256.strip().lower():
            raise BenchmarkProtocolError(
                f"Adapter weights SHA-256 mismatch: {st_sha} != {expected_adapter_sha256.strip().lower()}."
            )

    reg_entry: dict[str, Any] | None = None
    if registry_path is not None:
        if not registry_path.is_file():
            raise FileNotFoundError(f"Adapter provenance registry not found: {registry_path}")
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        bm_sha_upper = _sha256_canonical(benchmark_manifest).upper()
        if str(registry.get("benchmark_manifest_sha256", "")).upper() != bm_sha_upper:
            raise BenchmarkProtocolError(
                "Adapter registry benchmark_manifest_sha256 mismatches locked benchmark manifest."
            )
        reg_base = registry.get("base_model", {})
        if (
            reg_base.get("identifier") != base_model_id
            or reg_base.get("revision") != benchmark_manifest["base_model"]["revision"]
        ):
            raise BenchmarkProtocolError("Adapter registry base_model mismatches benchmark manifest.")
        reg_ds = registry.get("dataset")
        if not isinstance(reg_ds, dict):
            raise BenchmarkProtocolError("Adapter registry missing 'dataset' metadata block.")
        bm_data = benchmark_manifest.get("data_manifest", {})
        bm_splits = benchmark_manifest.get("splits", {})
        if (
            reg_ds.get("identifier") != bm_data.get("dataset_identifier")
            or reg_ds.get("revision") != bm_data.get("dataset_revision")
            or reg_ds.get("audit_policy_version") != bm_data.get("audit_policy_version")
            or str(reg_ds.get("dev_sha256", "")).lower()
            != str(bm_splits.get("dev", {}).get("sha256", "")).lower()
            or str(reg_ds.get("test_sha256", "")).lower()
            != str(bm_splits.get("test", {}).get("sha256", "")).lower()
        ):
            raise BenchmarkProtocolError(
                "Adapter registry dataset metadata/hashes mismatch locked benchmark manifest."
            )
        reg_entry = (registry.get("adapters") or {}).get(str(subset_size))
        if not isinstance(reg_entry, dict):
            raise BenchmarkProtocolError(
                f"Adapter registry missing entry for subset_size={subset_size}."
            )
        exp_st = reg_entry.get("adapter_model_safetensors_sha256")
        exp_cfg = reg_entry.get("adapter_config_json_sha256")
        if exp_st != st_sha:
            raise BenchmarkProtocolError(
                f"Adapter weights SHA-256 {st_sha} mismatches locked Issue #14 registry {exp_st}."
            )
        if exp_cfg != cfg_sha:
            raise BenchmarkProtocolError(
                f"Adapter config SHA-256 {cfg_sha} mismatches locked Issue #14 registry {exp_cfg}."
            )

    return {
        "subset_size": subset_size,
        "adapter_dir": str(adapter_dir.name),
        "adapter_model_safetensors_sha256": st_sha,
        "adapter_config_json_sha256": cfg_sha,
        "training_run_id": reg_entry.get("run_id") if reg_entry else None,
        "selected_checkpoint_dir": reg_entry.get("selected_checkpoint_dir") if reg_entry else None,
        "selected_step": reg_entry.get("selected_step") if reg_entry else None,
        "train_sha256": reg_entry.get("train_sha256") if reg_entry else None,
        "registry_verified": reg_entry is not None,
    }


def summarize_error_buckets(
    pred_rows: Sequence[dict[str, str]],
    preservation_report: dict[str, Any],
    *,
    baseline_pred_rows: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute raw-text-free aggregate error buckets for Issue #15 error analysis."""
    total = len(pred_rows)
    exact_match = 0
    under_norm_unchanged = 0
    partial_fix_incomplete = 0
    over_norm_or_regressed = 0
    clean_over_norm = 0
    drift_risk = 0

    for row in pred_rows:
        orig = row["original"]
        gold = row["normalized"]
        pred = row["prediction"]
        if pred == gold:
            exact_match += 1
            continue
        if orig == gold:
            clean_over_norm += 1
            over_norm_or_regressed += 1
        elif pred == orig:
            under_norm_unchanged += 1
        else:
            d_orig = edit_distance(orig, gold)
            d_pred = edit_distance(pred, gold)
            if d_pred < d_orig:
                partial_fix_incomplete += 1
            else:
                over_norm_or_regressed += 1
            words_g = max(len(gold.split()), 1)
            words_p = len(pred.split())
            len_ratio = words_p / words_g
            if _norm_char_sim(pred, gold) < 0.55 or len_ratio < 0.5 or len_ratio > 1.8:
                drift_risk += 1

    auto = preservation_report["automatic_checks"]
    cat_v = auto["category_violation_counts"]
    spurious = auto["spurious_insertion_counts"]

    vs_baseline: dict[str, Any] | None = None
    if baseline_pred_rows is not None:
        base_by_id: dict[str, dict[str, str]] = {}
        for base_row in baseline_pred_rows:
            bid = base_row.get("id")
            if not isinstance(bid, str) or bid in base_by_id:
                raise BenchmarkProtocolError(
                    f"Baseline comparison predictions contain invalid or duplicate id {bid!r}."
                )
            base_by_id[bid] = base_row
        if len(base_by_id) != total:
            raise BenchmarkProtocolError(
                f"Baseline comparison predictions row count ({len(base_by_id)}) mismatches evaluated predictions ({total})."
            )
        seen_pred_ids: set[str] = set()
        improved, same, regressed = 0, 0, 0
        for row in pred_rows:
            rid = row["id"]
            if rid in seen_pred_ids:
                raise BenchmarkProtocolError(
                    f"Evaluated predictions contain duplicate id {rid!r}."
                )
            seen_pred_ids.add(rid)
            if rid not in base_by_id:
                raise BenchmarkProtocolError(
                    f"Baseline comparison predictions missing id {rid!r}."
                )
            base_row = base_by_id[rid]
            if (
                base_row.get("original") != row["original"]
                or base_row.get("normalized") != row["normalized"]
            ):
                raise BenchmarkProtocolError(
                    f"Baseline comparison prediction reference mismatch at id {rid!r}."
                )
            d_base = edit_distance(base_row["prediction"], row["normalized"])
            d_sys = edit_distance(row["prediction"], row["normalized"])
            if d_sys < d_base:
                improved += 1
            elif d_sys == d_base:
                same += 1
            else:
                regressed += 1
        vs_baseline = {
            "compared_rows": total,
            "improved_over_baseline_count": improved,
            "unchanged_vs_baseline_count": same,
            "regressed_vs_baseline_count": regressed,
        }

    return {
        "schema_version": "1",
        "total_rows": total,
        "exact_match_count": exact_match,
        "under_normalized_unchanged_count": under_norm_unchanged,
        "partial_fix_incomplete_count": partial_fix_incomplete,
        "over_normalized_or_regressed_count": over_norm_or_regressed,
        "unchanged_subset_over_normalized_count": clean_over_norm,
        "meaning_drift_risk_heuristic_count": drift_risk,
        "category_violation_counts": dict(cat_v),
        "spurious_insertion_counts": dict(spurious),
        "vs_comparison_baseline": vs_baseline,
        "heuristic_note": (
            "Aggregate raw-free error buckets; meaning_drift_risk_heuristic_count uses "
            "surface similarity < 0.55 or word-count ratio outside [0.5, 1.8], not semantic proof."
        ),
    }


def _validate_adapter_resume_manifest(
    manifest_path: Path,
    *,
    benchmark_manifest_sha256: str,
    split: str,
    split_sha256: str,
    model_id: str,
    model_revision: str,
    precision: str,
    batch_size: int,
    subset_size: int,
    adapter_st_sha: str,
    adapter_cfg_sha: str,
    generation_params: dict[str, Any],
    current_git: dict[str, Any],
    current_python: str,
) -> dict[str, Any]:
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing.get("status") == "success":
        raise FileExistsError(
            f"Adapter evaluation run already succeeded at {manifest_path}; refusing to overwrite."
        )
    for k, expected in {
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "split": split,
        "split_sha256": split_sha256,
        "precision": precision,
        "batch_size": batch_size,
        "subset_size": subset_size,
        "generation_params": generation_params,
    }.items():
        if existing.get(k) != expected:
            raise BenchmarkProtocolError(
                f"Cannot resume adapter evaluation: {k!r} mismatches existing manifest."
            )
    model_meta = existing.get("model", {})
    if (
        model_meta.get("identifier") != model_id
        or model_meta.get("requested_revision") != model_revision
    ):
        raise BenchmarkProtocolError("Cannot resume adapter evaluation: base model/revision mismatch.")
    ad_meta = existing.get("adapter", {})
    if (
        ad_meta.get("adapter_model_safetensors_sha256") != adapter_st_sha
        or ad_meta.get("adapter_config_json_sha256") != adapter_cfg_sha
    ):
        raise BenchmarkProtocolError(
            "Cannot resume adapter evaluation: adapter weights/config checksum mismatch."
        )
    _verify_resume_git(existing.get("git"), current_git)
    existing_env = existing.get("environment") or {}
    if existing_env.get("python_version") != current_python:
        raise BenchmarkProtocolError(
            "Cannot resume adapter evaluation: python_version mismatch."
        )
    return existing


def recompute_adapter_evaluation_from_predictions(
    *,
    benchmark_manifest_path: Path,
    reference_split_path: Path,
    predictions_path: Path,
    subset_size: int,
    split: str = "test",
    compare_predictions_path: Path | None = None,
) -> dict[str, Any]:
    """Recompute exact Issue #15 summary + error buckets on CPU from saved private predictions."""
    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    ref_rows = _load_and_verify_reference_split(
        reference_split_path, benchmark_manifest, split=split
    )
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    pred_rows = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    preds_sha = sha256_file(predictions_path)
    summary = evaluate_against_protocol(
        pred_rows,
        ref_rows,
        benchmark_manifest,
        split=split,
        predictions_sha256=preds_sha,
        baseline_name=f"qwen25_15b_qlora_{subset_size}",
    )
    compare_rows: list[dict[str, str]] | None = None
    if compare_predictions_path is not None:
        if not compare_predictions_path.is_file():
            raise FileNotFoundError(
                f"Comparison predictions file not found: {compare_predictions_path}"
            )
        raw_compare = [
            json.loads(line)
            for line in compare_predictions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        compare_rows = validate_predictions_against_split(raw_compare, ref_rows, split=split)
    buckets = summarize_error_buckets(
        pred_rows,
        summary["preservation_report"],
        baseline_pred_rows=compare_rows,
    )
    return {"summary": summary, "error_buckets": buckets}


def evaluate_qlora_adapter(
    *,
    benchmark_manifest_path: Path,
    reference_split_path: Path,
    adapter_dir: Path,
    output_dir: Path,
    subset_size: int,
    split: str = "test",
    precision: str = "nf4",
    batch_size: int = 4,
    resume: bool = False,
    run_id: str | None = None,
    registry_path: Path | None = None,
    expected_adapter_sha256: str | None = None,
    compare_predictions_path: Path | None = None,
    repo_root: Path | None = None,
    command_argv: Sequence[str] = (),
) -> dict[str, Any]:
    """Run controlled evaluation for a single locked QLoRA adapter under shared inference contract."""
    if split not in ("dev", "test"):
        raise BenchmarkProtocolError(f"Unsupported split {split!r}; expected 'dev' or 'test'.")
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}."
        )
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer >= 1.")

    # Verify protocol, split hash, and adapter hashes BEFORE heavy GPU imports.
    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    bm_sha = _sha256_canonical(benchmark_manifest)
    ref_rows = _load_and_verify_reference_split(
        reference_split_path, benchmark_manifest, split=split
    )
    adapter_prov = verify_adapter_provenance(
        adapter_dir,
        subset_size=subset_size,
        benchmark_manifest=benchmark_manifest,
        expected_adapter_sha256=expected_adapter_sha256,
        registry_path=registry_path,
    )
    if compare_predictions_path is not None:
        if not compare_predictions_path.is_file():
            raise FileNotFoundError(
                f"Comparison predictions file not found: {compare_predictions_path}"
            )
        raw_compare = [
            json.loads(line)
            for line in compare_predictions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        validate_predictions_against_split(raw_compare, ref_rows, split=split)
    split_sha = benchmark_manifest["splits"][split]["sha256"]
    model_id = benchmark_manifest["base_model"]["identifier"]
    model_revision = benchmark_manifest["base_model"]["revision"]
    generation_params = benchmark_manifest["generation_params"]
    eval_name = f"qwen25_15b_qlora_{subset_size}"

    predictions_out = output_dir / "adapter_predictions.jsonl"
    manifest_out = output_dir / "adapter_eval_run_manifest.json"
    summary_out = output_dir / "adapter_eval_summary.json"
    buckets_out = output_dir / "adapter_error_buckets.json"

    if output_dir.is_symlink():
        raise FileExistsError(f"Output path cannot be a symlink: {output_dir}")
    if summary_out.exists():
        raise FileExistsError(
            f"Completed evaluation summary already exists at {summary_out}; refusing to overwrite."
        )

    resolved_repo = repo_root or Path(__file__).resolve().parents[2]
    current_git = collect_git_metadata(resolved_repo)
    current_python = sys.version.split()[0]

    prior: dict[str, Any] | None = None
    resumed_by_id: dict[str, dict[str, str]] = {}
    if resume:
        if manifest_out.is_file():
            prior = _validate_adapter_resume_manifest(
                manifest_out,
                benchmark_manifest_sha256=bm_sha,
                split=split,
                split_sha256=split_sha,
                model_id=model_id,
                model_revision=model_revision,
                precision=precision,
                batch_size=batch_size,
                subset_size=subset_size,
                adapter_st_sha=adapter_prov["adapter_model_safetensors_sha256"],
                adapter_cfg_sha=adapter_prov["adapter_config_json_sha256"],
                generation_params=generation_params,
                current_git=current_git,
                current_python=current_python,
            )
            _verify_partial_predictions_checksum(predictions_out, prior)
            resolved_run_id = str(prior.get("run_id") or run_id or generate_run_id())
        else:
            if predictions_out.exists():
                raise FileExistsError(
                    f"Found predictions without manifest at {output_dir}; cannot verify resume provenance."
                )
            resolved_run_id = run_id or generate_run_id()
        resumed_by_id = _validate_resumed_predictions(predictions_out, ref_rows, split=split)
    else:
        if predictions_out.exists() or manifest_out.exists() or summary_out.exists():
            raise FileExistsError(
                f"Existing evaluation artifacts found in {output_dir}; pass --resume or use a new directory."
            )
        resolved_run_id = run_id or generate_run_id()

    pending_items = [
        (idx, f"{split}-{idx:05d}", row)
        for idx, row in enumerate(ref_rows)
        if f"{split}-{idx:05d}" not in resumed_by_id
    ]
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
        "schema_version": 1,
        "run_id": resolved_run_id,
        "evaluation_name": eval_name,
        "subset_size": subset_size,
        "status": "running",
        "resumed_from_existing": resume and prior is not None,
        "resumed_rows": len(resumed_by_id),
        "resume_history": resume_history,
        "command_sanitized": sanitize_cli_argv(command_argv),
        "git": current_git,
        "benchmark_manifest_sha256": bm_sha,
        "data_manifest_sha256": benchmark_manifest["data_manifest"]["sha256"],
        "split": split,
        "split_sha256": split_sha,
        "total_split_rows": len(ref_rows),
        "model": {
            "identifier": model_id,
            "requested_revision": model_revision,
            "resolved_model_revision": prior_model.get("resolved_model_revision"),
            "tokenizer_revision": prior_model.get("tokenizer_revision"),
        },
        "adapter": adapter_prov,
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
        "error_buckets_sha256": None,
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
            import peft
            import torch
            import transformers
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch_mod = torch
            mods = {
                "torch": torch,
                "transformers": transformers,
                "peft": peft,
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
                raise RuntimeError("A CUDA GPU is required to run QLoRA adapter inference.")
            reset_cuda_peak_memory(torch)

            base_model = None
            peft_model = None
            tokenizer = None
            try:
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

                base_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
                peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
                eval_fn = getattr(peft_model, "eval", None)
                if callable(eval_fn):
                    eval_fn()

                resolved_m_rev = resolve_hf_revision(base_model, model_revision)
                resolved_t_rev = resolve_hf_revision(tokenizer, model_revision)
                if (
                    prior_model.get("resolved_model_revision") is not None
                    and resolved_m_rev != prior_model.get("resolved_model_revision")
                ):
                    raise BenchmarkProtocolError(
                        "Cannot resume adapter evaluation: resolved base model revision changed."
                    )
                if (
                    prior_model.get("tokenizer_revision") is not None
                    and resolved_t_rev != prior_model.get("tokenizer_revision")
                ):
                    raise BenchmarkProtocolError(
                        "Cannot resume adapter evaluation: resolved tokenizer revision changed."
                    )

                raw_gen_cfg, gen_kwargs, effective_gen_cfg = resolve_generation_contract(
                    generation_params, tokenizer, model=peft_model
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
                device = getattr(peft_model, "device", "cuda")
                with predictions_out.open("a", encoding="utf-8", newline="\n") as out_f:
                    for start in range(0, len(pending_items), batch_size):
                        chunk = pending_items[start : start + batch_size]
                        preds = generate_normalization_batch(
                            peft_model,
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
            finally:
                # Guarantee only one base model + adapter occupies GPU memory at any time.
                del peft_model, base_model, tokenizer
                gc.collect()
                cuda_mod = getattr(torch, "cuda", None)
                if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
                    try:
                        if cuda_mod.is_available():
                            cuda_mod.empty_cache()
                    except Exception:
                        pass

        stage = "evaluation"
        t_eval_0 = time.monotonic()
        recomputed = recompute_adapter_evaluation_from_predictions(
            benchmark_manifest_path=benchmark_manifest_path,
            reference_split_path=reference_split_path,
            predictions_path=predictions_out,
            subset_size=subset_size,
            split=split,
            compare_predictions_path=compare_predictions_path,
        )
        summary = recomputed["summary"]
        buckets = recomputed["error_buckets"]
        summary_out.write_bytes(_canonical_json_bytes(summary))
        buckets_out.write_bytes(_canonical_json_bytes(buckets))

        preds_sha = sha256_file(predictions_out)
        manifest_payload["timing"]["eval_seconds"] = round(time.monotonic() - t_eval_0, 3)
        manifest_payload["predictions_sha256"] = preds_sha
        manifest_payload["summary_sha256"] = sha256_file(summary_out)
        manifest_payload["error_buckets_sha256"] = sha256_file(buckets_out)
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
