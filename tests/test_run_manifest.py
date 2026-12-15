"""CPU-only tests for Issue #10 run manifest lifecycle, sanitization, and overwrite guards."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, train_qlora
from tests.test_preflight import _make_valid_modules
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from tests.test_training_gate import ROWS, run_without_heavy_modules, train_args
from vietnorm_qlora import run_manifest
from vietnorm_qlora.run_manifest import (
    allocate_run_dir,
    collect_parameter_counts,
    sanitize_cli_argv,
    sanitize_error,
    sanitize_text,
    select_best_dev_checkpoint,
)


def _make_fake_param(
    numel: int,
    requires_grad: bool,
    *,
    element_size: int = 2,
    quant_logical_shape: tuple[int, ...] | None = None,
):
    ns = types.SimpleNamespace(
        numel=lambda: numel,
        requires_grad=requires_grad,
        element_size=lambda: element_size,
    )
    if quant_logical_shape is not None:
        ns.quant_state = types.SimpleNamespace(shape=quant_logical_shape)
    return ns


def _install_fake_gpu_stack(
    monkeypatch,
    *,
    cuda_available: bool = True,
    train_exc: BaseException | None = None,
    with_checkpoint_dir: bool = True,
):
    fake_mods = _make_valid_modules(cuda_available=cuda_available)
    peak_state = {"alloc": 0, "res": 0}

    def _reset_peak():
        peak_state["alloc"] = 0
        peak_state["res"] = 0

    fake_mods["torch"].version = types.SimpleNamespace(cuda="12.6" if cuda_available else None)
    fake_mods["torch"].cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=_reset_peak,
        max_memory_allocated=lambda: peak_state["alloc"] if cuda_available else 0,
        max_memory_reserved=lambda: peak_state["res"] if cuda_available else 0,
    )

    class FakeDatasetObj(dict):
        pass

    fake_mods["datasets"].load_dataset = lambda kind, data_files: FakeDatasetObj(
        train="tr", validation="va"
    )

    # Logical total via get_nb_trainable_parameters = 2_010_000 (vs packed 4-bit storage elements = 1_000_000)
    fake_model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            use_cache=True, _commit_hash="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        ),
        get_nb_trainable_parameters=lambda: (10_000, 2_010_000),
        named_parameters=lambda: [
            (
                "base.qweight",
                _make_fake_param(
                    1_000_000, False, element_size=1, quant_logical_shape=(2_000_000,)
                ),
            ),
            ("lora.A", _make_fake_param(10_000, True, element_size=2)),
        ],
    )

    def _from_pretrained_model(*a, **k):
        peak_state["alloc"] = 1200 * 1024 * 1024
        peak_state["res"] = 1500 * 1024 * 1024
        return fake_model

    fake_tok = types.SimpleNamespace(
        pad_token=None,
        eos_token="</s>",
        init_kwargs={"_commit_hash": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},
        save_pretrained=lambda out: (Path(out) / "tokenizer_config.json").write_text(
            "{}\n", encoding="utf-8"
        ),
    )
    fake_mods["transformers"].AutoModelForCausalLM.from_pretrained = _from_pretrained_model
    fake_mods["transformers"].AutoTokenizer.from_pretrained = lambda *a, **k: fake_tok
    fake_mods["peft"].LoraConfig = lambda **kw: kw
    fake_mods["trl"].SFTConfig = lambda **kw: types.SimpleNamespace(**kw)

    def _make_trainer(*, model=None, args=None, **kwargs):
        out_path = Path(args.output_dir)

        def _train():
            peak_state["alloc"] = 2048 * 1024 * 1024
            peak_state["res"] = 3072 * 1024 * 1024
            if with_checkpoint_dir:
                ckpt = out_path / "checkpoint-1"
                ckpt.mkdir(parents=True, exist_ok=True)
                (ckpt / "trainer_state.json").write_text('{"step": 1}\n', encoding="utf-8")
            if train_exc is not None:
                raise train_exc

        def _save_model(out):
            p = Path(out)
            (p / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")

        return types.SimpleNamespace(
            model=model,
            train=_train,
            save_model=_save_model,
        )

    fake_mods["trl"].SFTTrainer = _make_trainer
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def l4_data_dir(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko bt", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup voi", "normalized": "bạn ơi giúp với", "type": "train"},
        {"original": "dev cau rieng biet", "normalized": "dev câu riêng biệt", "type": "dev"},
        {"original": "test cau khac han", "normalized": "test câu khác hẳn", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="fake-rev-123"))
    out = tmp_path / "data"
    assert (
        prepare_data.main(
            ["--source", "hf", "--audit", "--max-train", "2", "--output-dir", str(out)]
        )
        == 0
    )
    return out


def test_run_manifest_records_full_provenance_timing_memory_and_quant_params_on_success(
    l4_data_dir, tmp_path, monkeypatch
):
    _install_fake_gpu_stack(monkeypatch, cuda_available=True)
    runs_root = tmp_path / "runs"
    rc = train_qlora.main(
        train_args(
            l4_data_dir,
            "--out",
            str(runs_root),
            "--run-id",
            "smoke-t4-01",
            "--model-revision",
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )
    )
    assert rc == 0
    manifest_path = runs_root / "smoke-t4-01" / "run_manifest.json"
    raw_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(raw_text)

    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == "smoke-t4-01"
    assert manifest["status"] == "success"
    assert manifest["error"] is None
    assert manifest["seed"] == 42

    # Finding A: logical PEFT parameter counts vs packed 4-bit storage elements
    params = manifest["parameters"]
    assert params["total_parameters"] == 2_010_000
    assert params["trainable_parameters"] == 10_000
    assert params["trainable_ratio"] == round(10_000 / 2_010_000, 8)
    assert params["quantized_storage_elements"] == 1_000_000
    assert params["parameter_storage_bytes"] == 1_020_000
    assert params["count_method"] == "peft.get_nb_trainable_parameters"

    # Finding C: stage-level timing distinct from total_run_seconds
    timing = manifest["timing"]
    assert timing["total_run_seconds"] >= 0
    assert timing["model_load_seconds"] >= 0
    assert timing["train_seconds"] >= 0
    assert timing["save_seconds"] >= 0
    assert "wall_time_seconds" not in timing

    # Finding D: global run peak vs pure training peak memory
    mem = manifest["memory"]
    assert mem["run_peak_allocated_mb"] == 2048.0
    assert mem["run_peak_reserved_mb"] == 3072.0
    assert mem["training_peak_allocated_mb"] == 2048.0
    assert mem["training_peak_reserved_mb"] == 3072.0

    assert "checkpoint-1" in manifest["checkpoints"]
    assert "adapter_config.json" in manifest["artifacts"]
    assert "tokenizer_config.json" in manifest["artifacts"]
    assert len(manifest["artifact_tree_sha256"]) == 64
    for row in ROWS:
        assert row["original"] not in raw_text
        assert row["normalized"] not in raw_text
    assert "mik ko bt" not in raw_text


def test_quant_aware_parameter_fallback_without_peft_helper():
    model = types.SimpleNamespace(
        named_parameters=lambda: [
            ("bnb.4bit", _make_fake_param(512, False, element_size=1, quant_logical_shape=(1024,))),
            ("lora.B", _make_fake_param(64, True, element_size=2)),
        ]
    )
    counts = collect_parameter_counts(model)
    assert counts["count_method"] == "named_parameters_quant_aware"
    assert counts["total_parameters"] == 1088
    assert counts["trainable_parameters"] == 64
    assert counts["quantized_storage_elements"] == 512
    assert counts["parameter_storage_bytes"] == 512 + 128


def test_run_directory_exclusive_allocation_and_symlink_protection(
    l4_data_dir, tmp_path, monkeypatch, capsys
):
    _install_fake_gpu_stack(monkeypatch, cuda_available=True)
    runs_root = tmp_path / "runs"

    assert train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root))) == 0
    assert train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root))) == 0
    assert len([p for p in runs_root.iterdir() if p.is_dir()]) == 2

    # Exclusive allocation blocks concurrent/duplicate run_id even when folder is empty
    _, first_dir = allocate_run_dir(runs_root, "exclusive-id")
    assert first_dir.is_dir()
    with pytest.raises(FileExistsError, match="existing run directory"):
        allocate_run_dir(runs_root, "exclusive-id")

    # Passing an existing run directory directly as --out refuses reuse
    assert (
        train_qlora.main(
            train_args(l4_data_dir, "--out", str(first_dir.parent), "--run-id", "exclusive-id")
        )
        == 2
    )
    assert "Refusing to overwrite" in capsys.readouterr().err

    # Symlink rejection check (simulated is_symlink for Windows portability without Developer Mode)
    sym_target = runs_root / "sym-out"
    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self == sym_target else orig_is_symlink(self),
    )
    with pytest.raises(FileExistsError, match="symlink"):
        allocate_run_dir(sym_target, "run-x")


def test_failed_gpu_import_and_failed_preflight_lifecycle(
    l4_data_dir, tmp_path, monkeypatch, capsys
):
    # Case 1: Normal run fails on missing GPU package AFTER data gate PASS -> writes failed run_manifest.json
    real_import = __import__

    def _fail_transformers_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "transformers":
            raise ImportError("No module named 'transformers'", name="transformers")
        return real_import(name, globals, locals, fromlist, level)

    # Provide minimal torch so import stops on transformers cleanly
    fake_mods = _make_valid_modules(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_mods["torch"])
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    runs_root = tmp_path / "runs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.__import__", _fail_transformers_import)
        with pytest.raises(ImportError):
            train_qlora.main(
                train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "fail-import")
            )
    fail_imp = json.loads(
        (runs_root / "fail-import" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert fail_imp["status"] == "failed"
    assert fail_imp["error"]["stage"] == "gpu_imports"
    assert fail_imp["error"]["type"] == "ImportError"
    assert "transformers" in fail_imp["error"]["safe_summary"]

    # Case 2: Failed --preflight with --preflight-out persists artifact WITHOUT heavy imports or checkpoints
    (l4_data_dir / "manifest.json").unlink()
    preflight_file = tmp_path / "preflight_failed.json"
    out_dir = tmp_path / "no_ckpt_here"
    rc, attempts = run_without_heavy_modules(
        [
            "--train",
            str(l4_data_dir / "train.jsonl"),
            "--validation",
            str(l4_data_dir / "dev.jsonl"),
            "--out",
            str(out_dir),
            "--preflight",
            "--preflight-out",
            str(preflight_file),
        ]
    )
    assert rc == 2
    assert attempts == []
    assert not out_dir.exists()
    saved_pre = json.loads(preflight_file.read_text(encoding="utf-8"))
    assert saved_pre["status"] == "FAIL"
    assert saved_pre["data_gate"] == "FAIL"

    # Overwriting existing preflight file is refused
    assert (
        train_qlora.main(
            [
                "--train",
                str(l4_data_dir / "train.jsonl"),
                "--validation",
                str(l4_data_dir / "dev.jsonl"),
                "--preflight",
                "--preflight-out",
                str(preflight_file),
            ]
        )
        == 2
    )


def test_error_sanitization_withholds_raw_dataset_and_secrets_even_on_post_scan_failure(
    l4_data_dir, tmp_path, monkeypatch
):
    runs_root = tmp_path / "runs"
    raw_secret_and_corpus = (
        "Bad row content 'mik ko bt bn oi cho hoi cai' token=super_secret_123 "
        "hf_AbCdEfGhIjKlMnOpQr https://user:pw123@example.com/x"
    )
    _install_fake_gpu_stack(
        monkeypatch, cuda_available=True, train_exc=ValueError(raw_secret_and_corpus)
    )
    # Also simulate Finding G: collect_artifact_checksums crashes during failed run finalize
    monkeypatch.setattr(
        run_manifest,
        "collect_artifact_checksums",
        lambda run_dir: (_ for _ in ()).throw(OSError(13, "Permission denied")),
    )
    with pytest.raises(ValueError):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "fail-safe"))

    manifest = json.loads(
        (runs_root / "fail-safe" / "run_manifest.json").read_text(encoding="utf-8")
    )
    raw = json.dumps(manifest, ensure_ascii=False)
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "ValueError"
    assert manifest["error"]["stage"] == "training"
    # Raw dataset text AND secret strings must NOT be echoed
    assert "mik ko bt bn oi" not in raw
    assert "super_secret_123" not in raw
    assert "hf_AbCdEfGhIjKlMnOpQr" not in raw
    assert "pw123" not in raw
    # Finding G: secondary artifact error recorded cleanly without leaving status='running'
    assert manifest["artifact_collection_error"]["type"] == "PermissionError"
    assert manifest["artifact_collection_error"]["errno"] == 13


def test_interrupted_and_no_cuda_runs_record_controlled_status_and_null_memory(
    l4_data_dir, tmp_path, monkeypatch
):
    runs_root = tmp_path / "runs"
    _install_fake_gpu_stack(monkeypatch, cuda_available=True, train_exc=KeyboardInterrupt("SIGINT"))
    with pytest.raises(KeyboardInterrupt):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "int-01"))
    int_m = json.loads((runs_root / "int-01" / "run_manifest.json").read_text(encoding="utf-8"))
    assert int_m["status"] == "interrupted"

    _install_fake_gpu_stack(monkeypatch, cuda_available=False)
    with pytest.raises(RuntimeError, match="CUDA GPU is required"):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "nocuda-01"))
    nocuda = json.loads((runs_root / "nocuda-01" / "run_manifest.json").read_text(encoding="utf-8"))
    assert nocuda["status"] == "failed"
    assert nocuda["error"]["stage"] == "cuda_check"
    assert nocuda["memory"]["run_peak_allocated_mb"] is None
    assert nocuda["memory"]["training_peak_allocated_mb"] is None


def test_sanitize_cli_argv_and_error_oom():
    cmd = sanitize_cli_argv(["--token", "secret_abc", "--api-key=xyz123", "--out", "outputs/run1"])
    assert "secret_abc" not in cmd
    assert "xyz123" not in cmd
    assert "[REDACTED]" in cmd

    oom = sanitize_error(
        RuntimeError("CUDA out of memory. Tried to allocate 2 GiB (mik ko bt)"), stage="training"
    )
    assert oom["cuda_oom"] is True
    assert "mik ko bt" not in oom["safe_summary"]
    assert sanitize_text("Bearer my_secret_val " + ("a" * 600), max_length=120).endswith("...")
    assert (
        os.strerror(2)
        in sanitize_error(OSError(2, "missing 'secret row'"), stage="save")["safe_summary"]
    )


def test_select_best_dev_checkpoint_prefers_lowest_eval_loss_and_ties_to_smaller_step(tmp_path):
    run_dir = tmp_path / "run_1k"
    (run_dir / "checkpoint-125").mkdir(parents=True)
    (run_dir / "checkpoint-250").mkdir(parents=True)

    # Earlier epoch has lower eval_loss -> selected over later epoch
    sel1 = select_best_dev_checkpoint(
        [
            {"loss": 0.9, "step": 10},
            {"eval_loss": 0.72, "epoch": 1.0, "step": 125},
            {"eval_loss": 0.78, "epoch": 2.0, "step": 250},
        ],
        run_dir,
    )
    assert sel1 is not None
    assert sel1["selected_step"] == 125
    assert sel1["selected_eval_loss"] == 0.72
    assert sel1["selected_checkpoint_dir"] == "checkpoint-125"
    assert sel1["selected_checkpoint_exists"] is True
    assert sel1["forbid_test_tuning"] is True
    assert (
        sel1["decision_provenance"]
        == "specified_after_issue_12_test_baseline_before_issue_14_training"
    )

    # Exact tie breaks to smaller global_step
    sel2 = select_best_dev_checkpoint(
        [
            {"eval_loss": float("nan"), "epoch": 0.5, "step": 50},
            {"eval_loss": 0.75, "epoch": 2.0, "step": 250},
            {"eval_loss": 0.75, "epoch": 1.0, "step": 125},
        ],
        run_dir,
    )
    assert sel2 is not None
    assert sel2["selected_step"] == 125
    assert len(sel2["candidates"]) == 2
