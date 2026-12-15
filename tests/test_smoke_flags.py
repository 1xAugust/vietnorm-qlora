"""CPU-only tests for Issue #13 smoke-run --max-steps support (without running GPU)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, train_qlora
from tests.test_preflight import _make_valid_modules
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from tests.test_run_manifest import _make_fake_param
from tests.test_training_gate import train_args


@pytest.fixture
def smoke_data_dir(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko bt", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup voi", "normalized": "bạn ơi giúp với", "type": "train"},
        {"original": "dev cau rieng biet", "normalized": "dev câu riêng biệt", "type": "dev"},
        {"original": "test cau khac han", "normalized": "test câu khác hẳn", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    out = tmp_path / "data"
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(out)]) == 0
    return out


def _install_smoke_trainer_stack(
    monkeypatch,
    *,
    train_loss: object = 1.25,
    eval_loss: object = 1.15,
    global_step: object = 2,
    omit_eval_key: bool = False,
    log_history: list[dict[str, object]] | None = None,
    checkpoint_steps: list[int] | None = None,
):
    fake_mods = _make_valid_modules(cuda_available=True)
    fake_mods["torch"].version = types.SimpleNamespace(cuda="12.6")
    fake_mods["torch"].cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1024 * 1024 * 1024,
        max_memory_reserved=lambda: 1536 * 1024 * 1024,
    )

    class FakeDatasetObj(dict):
        pass

    fake_mods["datasets"].load_dataset = lambda kind, data_files: FakeDatasetObj(
        train="tr", validation="va"
    )
    fake_model = types.SimpleNamespace(
        config=types.SimpleNamespace(use_cache=True),
        get_nb_trainable_parameters=lambda: (1000, 100000),
        named_parameters=lambda: [("lora.A", _make_fake_param(1000, True))],
    )
    fake_tok = types.SimpleNamespace(
        pad_token=None,
        eos_token="</s>",
        init_kwargs={},
        save_pretrained=lambda out: (Path(out) / "tokenizer.json").write_text(
            "{}", encoding="utf-8"
        ),
    )
    captured: dict[str, object] = {"eval_called": False}

    def _sft_config(**kw):
        captured["sft_config"] = kw
        return types.SimpleNamespace(**kw)

    def _make_trainer(*, model=None, args=None, **kw):
        def _train():
            if checkpoint_steps and args is not None and hasattr(args, "output_dir"):
                for step in checkpoint_steps:
                    ckpt_dir = Path(args.output_dir) / f"checkpoint-{step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    (ckpt_dir / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
            return types.SimpleNamespace(global_step=global_step, training_loss=train_loss)

        def _evaluate():
            captured["eval_called"] = True
            return {} if omit_eval_key else {"eval_loss": eval_loss}

        def _save_model(out):
            (Path(out) / "adapter_config.json").write_text("{}", encoding="utf-8")

        return types.SimpleNamespace(
            model=model,
            state=types.SimpleNamespace(
                global_step=global_step,
                log_history=log_history if log_history is not None else [],
            ),
            train=_train,
            evaluate=_evaluate,
            save_model=_save_model,
        )

    fake_mods["transformers"].AutoModelForCausalLM.from_pretrained = lambda *a, **k: fake_model
    fake_mods["transformers"].AutoTokenizer.from_pretrained = lambda *a, **k: fake_tok
    fake_mods["peft"].LoraConfig = lambda **kw: kw
    fake_mods["trl"].SFTConfig = _sft_config
    fake_mods["trl"].SFTTrainer = _make_trainer
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return captured


@pytest.mark.parametrize("bad_steps", ["0", "-2", "-10"])
def test_invalid_max_steps_rejected(smoke_data_dir, bad_steps):
    with pytest.raises(SystemExit) as caught:
        train_qlora.main(train_args(smoke_data_dir, "--max-steps", bad_steps))
    assert caught.value.code == 2


def test_default_max_steps_preserves_epoch_defaults_and_skips_extra_eval(
    smoke_data_dir, tmp_path, monkeypatch
):
    captured = _install_smoke_trainer_stack(monkeypatch, global_step=10)
    runs_root = tmp_path / "runs"
    rc = train_qlora.main(
        train_args(smoke_data_dir, "--out", str(runs_root), "--run-id", "default-epochs")
    )
    assert rc == 0
    assert "max_steps" not in captured["sft_config"]
    assert "logging_nan_inf_filter" not in captured["sft_config"]
    assert captured["eval_called"] is False
    manifest = json.loads(
        (runs_root / "default-epochs" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["smoke_run"] is False
    assert manifest["hyperparameters"]["max_steps"] == -1
    assert manifest["hyperparameters"]["num_train_epochs"] == 2
    assert manifest["timing"]["eval_seconds"] is None


def test_smoke_max_steps_runs_dev_eval_disables_nan_filter_and_records_metrics(
    smoke_data_dir, tmp_path, monkeypatch
):
    captured = _install_smoke_trainer_stack(
        monkeypatch,
        train_loss=1.42,
        eval_loss=1.31,
        global_step=2,
        log_history=[{"loss": 1.5, "step": 1}, {"loss": 1.34, "step": 2}],
    )
    runs_root = tmp_path / "runs"
    rc = train_qlora.main(
        train_args(
            smoke_data_dir,
            "--out",
            str(runs_root),
            "--run-id",
            "smoke-2-steps",
            "--max-steps",
            "2",
        )
    )
    assert rc == 0
    assert captured["sft_config"]["max_steps"] == 2
    assert captured["sft_config"]["logging_nan_inf_filter"] is False
    assert captured["eval_called"] is True
    manifest = json.loads(
        (runs_root / "smoke-2-steps" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "success"
    assert manifest["smoke_run"] is True
    assert manifest["hyperparameters"]["max_steps"] == 2
    assert manifest["hyperparameters"]["logging_nan_inf_filter"] is False
    assert manifest["training_metrics"] == {
        "actual_steps": 2,
        "eval_loss": 1.31,
        "losses_finite": True,
        "train_loss": 1.42,
    }
    assert manifest["timing"]["eval_seconds"] >= 0


@pytest.mark.parametrize(
    ("train_loss", "eval_loss", "omit_eval_key"),
    [
        (float("nan"), 1.0, False),
        (1.0, float("inf"), False),
        (None, 1.0, False),
        (1.0, None, False),
        (1.0, 1.0, True),
        (True, 1.0, False),
    ],
)
def test_missing_or_non_finite_smoke_loss_fails_and_records_status(
    smoke_data_dir, tmp_path, monkeypatch, train_loss, eval_loss, omit_eval_key
):
    _install_smoke_trainer_stack(
        monkeypatch,
        train_loss=train_loss,
        eval_loss=eval_loss,
        global_step=2,
        omit_eval_key=omit_eval_key,
    )
    runs_root = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="requires finite numeric train_loss"):
        train_qlora.main(
            train_args(
                smoke_data_dir,
                "--out",
                str(runs_root),
                "--run-id",
                "bad-loss",
                "--max-steps",
                "2",
            )
        )
    manifest = json.loads(
        (runs_root / "bad-loss" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed"
    assert manifest["training_metrics"]["losses_finite"] is False


@pytest.mark.parametrize("bad_step", [1, 3, None, True])
def test_smoke_run_requires_exact_actual_steps_match(
    smoke_data_dir, tmp_path, monkeypatch, bad_step
):
    _install_smoke_trainer_stack(monkeypatch, train_loss=1.2, eval_loss=1.1, global_step=bad_step)
    runs_root = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="actual_steps=2"):
        train_qlora.main(
            train_args(
                smoke_data_dir,
                "--out",
                str(runs_root),
                "--run-id",
                "bad-step",
                "--max-steps",
                "2",
            )
        )
    manifest = json.loads(
        (runs_root / "bad-step" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed"


def test_smoke_run_catches_non_finite_log_history_loss(smoke_data_dir, tmp_path, monkeypatch):
    _install_smoke_trainer_stack(
        monkeypatch,
        train_loss=1.2,
        eval_loss=1.1,
        global_step=2,
        log_history=[{"loss": float("nan"), "step": 1}, {"loss": 1.2, "step": 2}],
    )
    runs_root = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="requires finite numeric train_loss"):
        train_qlora.main(
            train_args(
                smoke_data_dir,
                "--out",
                str(runs_root),
                "--run-id",
                "bad-hist",
                "--max-steps",
                "2",
            )
        )
    manifest = json.loads(
        (runs_root / "bad-hist" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed"
    assert manifest["training_metrics"]["losses_finite"] is False


def test_full_epoch_run_records_dev_checkpoint_selection_without_extra_eval(
    smoke_data_dir, tmp_path, monkeypatch
):
    runs_root = tmp_path / "runs"
    captured = _install_smoke_trainer_stack(
        monkeypatch,
        train_loss=0.81,
        global_step=250,
        log_history=[
            {"loss": 0.95, "step": 50},
            {"eval_loss": 0.69, "epoch": 1.0, "step": 125},
            {"eval_loss": 0.74, "epoch": 2.0, "step": 250},
        ],
        checkpoint_steps=[125, 250],
    )
    rc = train_qlora.main(
        train_args(smoke_data_dir, "--out", str(runs_root), "--run-id", "exp14-run")
    )
    assert rc == 0
    assert captured["eval_called"] is False
    manifest = json.loads(
        (runs_root / "exp14-run" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["timing"]["eval_seconds"] is None
    assert manifest["training_metrics"]["eval_loss"] == 0.69
    assert manifest["checkpoint_selection"]["selected_step"] == 125
    assert manifest["checkpoint_selection"]["selected_checkpoint_dir"] == "checkpoint-125"
    assert manifest["checkpoint_selection"]["selected_checkpoint_exists"] is True
