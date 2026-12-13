"""CPU-only tests for Issue #10 run manifest lifecycle, sanitization, and overwrite guards."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, train_qlora
from tests.test_preflight import _make_valid_modules
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from tests.test_training_gate import ROWS, run_without_heavy_modules, train_args
from vietnorm_qlora.run_manifest import allocate_run_dir, sanitize_text


def _make_fake_param(numel: int, requires_grad: bool):
    return types.SimpleNamespace(numel=lambda: numel, requires_grad=requires_grad)


def _install_fake_gpu_stack(
    monkeypatch,
    *,
    cuda_available: bool = True,
    train_exc: BaseException | None = None,
    with_checkpoint_dir: bool = True,
):
    fake_mods = _make_valid_modules(cuda_available=cuda_available)
    fake_mods["torch"].version = types.SimpleNamespace(cuda="12.6" if cuda_available else None)
    fake_mods["torch"].cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 2048 * 1024 * 1024 if cuda_available else 0,
        max_memory_reserved=lambda: 3072 * 1024 * 1024 if cuda_available else 0,
    )

    class FakeDatasetObj(dict):
        pass

    fake_mods["datasets"].load_dataset = lambda kind, data_files: FakeDatasetObj(
        train="tr", validation="va"
    )

    fake_model = types.SimpleNamespace(
        config=types.SimpleNamespace(use_cache=True, _commit_hash="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
        named_parameters=lambda: [
            ("base.weight", _make_fake_param(1_000_000, False)),
            ("lora.A", _make_fake_param(10_000, True)),
        ],
    )
    fake_tok = types.SimpleNamespace(
        pad_token=None,
        eos_token="</s>",
        init_kwargs={"_commit_hash": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},
        save_pretrained=lambda out: (Path(out) / "tokenizer_config.json").write_text(
            "{}\n", encoding="utf-8"
        ),
    )
    fake_mods["transformers"].AutoModelForCausalLM.from_pretrained = lambda *a, **k: fake_model
    fake_mods["transformers"].AutoTokenizer.from_pretrained = lambda *a, **k: fake_tok
    fake_mods["peft"].LoraConfig = lambda **kw: kw
    fake_mods["trl"].SFTConfig = lambda **kw: types.SimpleNamespace(**kw)

    def _make_trainer(*, model=None, args=None, **kwargs):
        out_path = Path(args.output_dir)

        def _train():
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


def test_run_manifest_records_full_provenance_and_checksums_on_success(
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
    assert manifest_path.is_file()
    raw_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(raw_text)

    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == "smoke-t4-01"
    assert manifest["status"] == "success"
    assert manifest["error"] is None
    assert manifest["seed"] == 42
    assert manifest["model"]["base_model_identifier"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert manifest["model"]["resolved_model_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert manifest["model"]["tokenizer_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert manifest["data"]["audit_policy_version"] == "l4-v1"
    assert manifest["data"]["data_audit_status"] == "PASS"
    assert manifest["data"]["subset_size"] == 2
    assert len(manifest["data"]["data_manifest_sha256"]) == 64
    assert len(manifest["data"]["train_sha256"]) == 64
    assert len(manifest["data"]["dev_sha256"]) == 64
    assert manifest["environment"]["gpu_name"] == "Tesla T4"
    assert manifest["environment"]["gpu_vram_gb"] == 16.0
    assert manifest["environment"]["packages"]["trl"] == "0.29.1"
    assert manifest["parameters"]["total_parameters"] == 1_010_000
    assert manifest["parameters"]["trainable_parameters"] == 10_000
    assert manifest["parameters"]["trainable_ratio"] == round(10_000 / 1_010_000, 8)
    assert manifest["timing"]["wall_time_seconds"] >= 0
    assert manifest["memory"]["peak_allocated_mb"] == 2048.0
    assert manifest["memory"]["peak_reserved_mb"] == 3072.0
    assert "checkpoint-1" in manifest["checkpoints"]
    assert "adapter_config.json" in manifest["artifacts"]
    assert "tokenizer_config.json" in manifest["artifacts"]
    assert len(manifest["artifact_tree_sha256"]) == 64
    for row in ROWS:
        assert row["original"] not in raw_text
        assert row["normalized"] not in raw_text
    assert "mik ko bt" not in raw_text


def test_run_directory_protection_blocks_overwrite_and_isolates_runs(
    l4_data_dir, tmp_path, monkeypatch, capsys
):
    _install_fake_gpu_stack(monkeypatch, cuda_available=True)
    runs_root = tmp_path / "runs"

    # Two runs without --run-id isolate cleanly into separate dirs
    assert train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root))) == 0
    assert train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root))) == 0
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 2

    # Explicit duplicate --run-id refuses overwrite with exit 2 and leaves original untouched
    assert (
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "fixed-01"))
        == 0
    )
    orig_bytes = (runs_root / "fixed-01" / "run_manifest.json").read_bytes()
    assert (
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "fixed-01"))
        == 2
    )
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert (runs_root / "fixed-01" / "run_manifest.json").read_bytes() == orig_bytes

    # Passing an existing run directory directly as --out refuses reuse
    assert (
        train_qlora.main(
            train_args(l4_data_dir, "--out", str(runs_root / "fixed-01"), "--run-id", "nested")
        )
        == 2
    )
    for bad_id in ("../escape", "a/b", "."):
        with pytest.raises(ValueError, match="Invalid --run-id"):
            allocate_run_dir(tmp_path / "x", bad_id)


def test_failed_and_interrupted_runs_write_sanitized_manifest_without_fake_gpu_metrics(
    l4_data_dir, tmp_path, monkeypatch
):
    runs_root = tmp_path / "runs"

    # Secret sanitization check on exception message during training failure
    secret_exc = RuntimeError(
        "Auth failed token=super_secret_123 hf_AbCdEfGhIjKlMnOpQr ghp_1234567890abcdef https://user:pw123@example.com/x"
    )
    _install_fake_gpu_stack(monkeypatch, cuda_available=True, train_exc=secret_exc)
    with pytest.raises(RuntimeError):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "fail-sec"))
    fail_manifest = json.loads(
        (runs_root / "fail-sec" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert fail_manifest["status"] == "failed"
    msg = fail_manifest["error"]["message"]
    assert "super_secret_123" not in msg
    assert "hf_AbCdEfGhIjKlMnOpQr" not in msg
    assert "ghp_1234567890abcdef" not in msg
    assert "pw123" not in msg
    assert "[REDACTED_HF_TOKEN]" in msg
    assert "[REDACTED_GH_TOKEN]" in msg

    # KeyboardInterrupt marks interrupted
    _install_fake_gpu_stack(monkeypatch, cuda_available=True, train_exc=KeyboardInterrupt("SIGINT"))
    with pytest.raises(KeyboardInterrupt):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "int-01"))
    int_manifest = json.loads(
        (runs_root / "int-01" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert int_manifest["status"] == "interrupted"

    # Missing CUDA fails without fabricating GPU metrics
    _install_fake_gpu_stack(monkeypatch, cuda_available=False)
    with pytest.raises(RuntimeError, match="CUDA GPU is required"):
        train_qlora.main(train_args(l4_data_dir, "--out", str(runs_root), "--run-id", "nocuda-01"))
    nocuda = json.loads(
        (runs_root / "nocuda-01" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert nocuda["status"] == "failed"
    assert nocuda["environment"]["cuda_available"] is False
    assert nocuda["environment"]["gpu_name"] is None
    assert nocuda["memory"]["peak_allocated_mb"] is None
    assert nocuda["parameters"]["trainable_parameters"] is None


def test_data_gate_failure_leaves_out_dir_untouched_and_skips_heavy_imports(l4_data_dir, tmp_path):
    (l4_data_dir / "manifest.json").unlink()
    out_root = tmp_path / "untouched_runs"
    result, attempts = run_without_heavy_modules(
        train_args(l4_data_dir, "--out", str(out_root), "--run-id", "blocked")
    )
    assert result == 2
    assert attempts == []
    assert not out_root.exists()


def test_sanitize_text_truncates_and_redacts():
    redacted = sanitize_text("Bearer my_secret_val api_key=xyz987 " + ("a" * 1200), max_length=120)
    assert "my_secret_val" not in redacted
    assert "xyz987" not in redacted
    assert len(redacted) == 120
    assert redacted.endswith("...")
