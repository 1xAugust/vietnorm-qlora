"""CPU-only regression tests for Issue #13 FP16 adapter dtype compatibility."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, train_qlora
from tests.test_preflight import _make_valid_modules
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from tests.test_training_gate import train_args
from vietnorm_qlora.dtype_guard import (
    collect_parameter_dtypes,
    ensure_fp16_compatible_trainable_dtypes,
)


class _FakeDataTensor:
    def __init__(self, dtype: str, numel: int, *, floating: bool = True) -> None:
        self.dtype = dtype
        self._numel = numel
        self.floating = floating

    def to(self, target_dtype: object) -> _FakeDataTensor:
        return _FakeDataTensor(str(target_dtype), self._numel, floating=True)


class _FakeParam:
    def __init__(
        self,
        numel: int,
        requires_grad: bool,
        dtype: str,
        *,
        floating: bool = True,
        element_size: int = 2,
        quant_logical_shape: tuple[int, ...] | None = None,
    ) -> None:
        self._numel = numel
        self.requires_grad = requires_grad
        self._element_size = element_size
        self.data = _FakeDataTensor(dtype, numel, floating=floating)
        if quant_logical_shape is not None:
            self.quant_state = types.SimpleNamespace(shape=quant_logical_shape)

    @property
    def dtype(self) -> str:
        return self.data.dtype

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size

    def is_floating_point(self) -> bool:
        return self.data.floating


def _make_torch_stub():
    return types.SimpleNamespace(
        float16="torch.float16",
        bfloat16="torch.bfloat16",
        float32="torch.float32",
        uint8="torch.uint8",
    )


def test_casts_trainable_bf16_and_fp16_to_fp32_preserving_frozen_and_quantized():
    torch_stub = _make_torch_stub()
    q_base = _FakeParam(
        1024,
        False,
        "torch.uint8",
        floating=False,
        element_size=1,
        quant_logical_shape=(2048,),
    )
    frozen_norm = _FakeParam(128, False, "torch.bfloat16", floating=True, element_size=2)
    frozen_half = _FakeParam(64, False, "torch.float16", floating=True, element_size=2)
    lora_bf16 = _FakeParam(256, True, "torch.bfloat16", floating=True, element_size=2)
    lora_fp16 = _FakeParam(128, True, "torch.float16", floating=True, element_size=2)
    lora_fp32 = _FakeParam(32, True, "torch.float32", floating=True, element_size=4)

    model = types.SimpleNamespace(
        named_parameters=lambda: [
            ("base.qweight", q_base),
            ("base.norm.weight", frozen_norm),
            ("base.lm_head.weight", frozen_half),
            ("lora_A.weight", lora_bf16),
            ("lora_B.weight", lora_fp16),
            ("lora_C.weight", lora_fp32),
        ]
    )

    summary = ensure_fp16_compatible_trainable_dtypes(
        model, torch_stub, fp16=True, bf16=False
    )

    # Trainable bf16 and fp16 converted to fp32; trainable fp32 untouched
    assert lora_bf16.dtype == "torch.float32"
    assert lora_fp16.dtype == "torch.float32"
    assert lora_fp32.dtype == "torch.float32"
    assert lora_bf16.requires_grad is True
    assert lora_fp16.requires_grad is True
    assert lora_fp32.requires_grad is True

    # Frozen base weights and quantized 4-bit weights must NEVER change
    assert q_base.dtype == "torch.uint8"
    assert q_base.requires_grad is False
    assert frozen_norm.dtype == "torch.bfloat16"
    assert frozen_norm.requires_grad is False
    assert frozen_half.dtype == "torch.float16"
    assert frozen_half.requires_grad is False

    assert summary["conversion_applied"] is True
    assert summary["converted_tensors"] == 2
    assert summary["converted_elements"] == 256 + 128
    assert summary["converted_from_dtypes"] == {"bfloat16": 1, "float16": 1}
    assert summary["fp16_scaler_compatible"] is True
    assert summary["before"]["trainable_by_dtype"] == {
        "bfloat16": 1,
        "float16": 1,
        "float32": 1,
    }
    assert summary["after"]["trainable_by_dtype"] == {"float32": 3}
    assert summary["after"]["trainable_elements"] == 256 + 128 + 32
    assert summary["after"]["frozen_by_dtype"] == {
        "bfloat16": 1,
        "float16": 1,
        "uint8": 1,
    }
    assert summary["after"]["quantized_by_dtype"] == {"uint8": 1}


def test_trainable_fp32_already_clean_skips_conversion():
    torch_stub = _make_torch_stub()
    lora_fp32 = _FakeParam(100, True, "torch.float32", floating=True, element_size=4)
    frozen_bf16 = _FakeParam(200, False, "torch.bfloat16", floating=True, element_size=2)
    model = types.SimpleNamespace(
        named_parameters=lambda: [("lora.weight", lora_fp32), ("base.weight", frozen_bf16)]
    )

    summary = ensure_fp16_compatible_trainable_dtypes(
        model, torch_stub, fp16=True, bf16=False
    )
    assert summary["conversion_applied"] is False
    assert summary["converted_tensors"] == 0
    assert summary["converted_elements"] == 0
    assert summary["fp16_scaler_compatible"] is True
    assert frozen_bf16.dtype == "torch.bfloat16"


def test_rejects_zero_trainable_params_and_unconvertible_trainable_bf16():
    torch_stub = _make_torch_stub()
    frozen_only = types.SimpleNamespace(
        named_parameters=lambda: [
            ("base.weight", _FakeParam(50, False, "torch.float16", floating=True))
        ]
    )
    with pytest.raises(RuntimeError, match="No trainable parameters"):
        ensure_fp16_compatible_trainable_dtypes(
            frozen_only, torch_stub, fp16=True, bf16=False
        )

    broken_param = types.SimpleNamespace(
        numel=lambda: 16,
        requires_grad=True,
        dtype="torch.bfloat16",
        is_floating_point=lambda: True,
        data=types.SimpleNamespace(dtype="torch.bfloat16"),  # missing .to()
    )
    broken_model = types.SimpleNamespace(named_parameters=lambda: [("lora.bad", broken_param)])
    with pytest.raises(RuntimeError, match="cannot be cast"):
        ensure_fp16_compatible_trainable_dtypes(
            broken_model, torch_stub, fp16=True, bf16=False
        )

    no_cast_param = _FakeParam(16, True, "torch.bfloat16", floating=True)
    no_cast_param.data.to = lambda target: _FakeDataTensor("torch.bfloat16", 16, floating=True)
    still_bf16 = types.SimpleNamespace(named_parameters=lambda: [("lora.stuck", no_cast_param)])
    with pytest.raises(RuntimeError, match="Incompatible trainable parameter dtype"):
        ensure_fp16_compatible_trainable_dtypes(
            still_bf16, torch_stub, fp16=True, bf16=False
        )

    assert collect_parameter_dtypes(still_bf16)["trainable_by_dtype"] == {"bfloat16": 1}


@pytest.fixture
def smoke_l4_data_dir(tmp_path, monkeypatch):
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


def test_train_qlora_converts_trl_bf16_adapters_before_train_and_preserves_defaults(
    smoke_l4_data_dir, tmp_path, monkeypatch
):
    fake_mods = _make_valid_modules(cuda_available=True)
    fake_mods["torch"].float32 = "torch.float32"
    fake_mods["torch"].bfloat16 = "torch.bfloat16"
    fake_mods["torch"].version = types.SimpleNamespace(cuda="12.6")
    fake_mods["torch"].cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1024**3,
        max_memory_reserved=lambda: 2 * 1024**3,
    )

    class FakeDatasetObj(dict):
        pass

    fake_mods["datasets"].load_dataset = lambda kind, data_files: FakeDatasetObj(
        train="tr", validation="va"
    )

    q_base = _FakeParam(
        1_000_000,
        False,
        "torch.uint8",
        floating=False,
        element_size=1,
        quant_logical_shape=(2_000_000,),
    )
    frozen_bf16 = _FakeParam(2_000, False, "torch.bfloat16", floating=True, element_size=2)
    lora_param = _FakeParam(10_000, True, "torch.float32", floating=True, element_size=4)

    base_model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            use_cache=True, _commit_hash="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        ),
        get_nb_trainable_parameters=lambda: (10_000, 2_012_000),
        named_parameters=lambda: [
            ("base.qweight", q_base),
            ("base.norm", frozen_bf16),
            ("lora.A", lora_param),
        ],
    )
    fake_tok = types.SimpleNamespace(
        pad_token=None,
        eos_token="</s>",
        init_kwargs={"_commit_hash": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},
        save_pretrained=lambda out: (Path(out) / "tokenizer.json").write_text("{}", encoding="utf-8"),
    )

    observed: dict[str, object] = {}

    def _capture_bnb(**kw):
        observed["bnb_config"] = kw
        return types.SimpleNamespace(**kw)

    def _capture_lora(**kw):
        observed["lora_config"] = kw
        return kw

    def _capture_sft_config(**kw):
        observed["sft_config"] = kw
        return types.SimpleNamespace(**kw)

    def _make_trl_0291_trainer(*, model=None, args=None, **kw):
        # Reproduce TRL v0.29.1 lines 782-785: unconditionally cast trainable params to bf16
        for _, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to("torch.bfloat16")

        def _train():
            # At train()/optimizer creation time, all trainable params must already be float32!
            observed["trainable_dtypes_at_train"] = [
                p.dtype for _, p in model.named_parameters() if p.requires_grad
            ]
            assert observed["trainable_dtypes_at_train"] == ["torch.float32"]
            assert frozen_bf16.dtype == "torch.bfloat16"
            assert q_base.dtype == "torch.uint8"
            return types.SimpleNamespace(global_step=2, training_loss=1.23)

        def _evaluate():
            return {"eval_loss": 1.11}

        def _save_model(out):
            (Path(out) / "adapter_config.json").write_text("{}", encoding="utf-8")

        return types.SimpleNamespace(
            model=model,
            optimizer=None,
            state=types.SimpleNamespace(global_step=2, log_history=[{"loss": 1.23}]),
            train=_train,
            evaluate=_evaluate,
            save_model=_save_model,
        )

    fake_mods["transformers"].BitsAndBytesConfig = _capture_bnb
    fake_mods["transformers"].AutoModelForCausalLM.from_pretrained = lambda *a, **k: base_model
    fake_mods["transformers"].AutoTokenizer.from_pretrained = lambda *a, **k: fake_tok
    fake_mods["peft"].LoraConfig = _capture_lora
    fake_mods["trl"].SFTConfig = _capture_sft_config
    fake_mods["trl"].SFTTrainer = _make_trl_0291_trainer
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    runs_root = tmp_path / "runs"
    rc = train_qlora.main(
        train_args(
            smoke_l4_data_dir,
            "--out",
            str(runs_root),
            "--run-id",
            "trl-bf16-fix",
            "--model-revision",
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "--max-steps",
            "2",
        )
    )
    assert rc == 0
    assert observed["trainable_dtypes_at_train"] == ["torch.float32"]

    # Training defaults and QLoRA/LoRA configs remain unchanged
    assert observed["bnb_config"] == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "float16",
    }
    assert observed["lora_config"] == {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    assert observed["sft_config"]["fp16"] is True
    assert observed["sft_config"]["bf16"] is False
    assert observed["sft_config"]["learning_rate"] == 1e-4
    assert observed["sft_config"]["per_device_train_batch_size"] == 1
    assert observed["sft_config"]["gradient_accumulation_steps"] == 8
    assert observed["sft_config"]["max_length"] == 512
    assert observed["sft_config"]["completion_only_loss"] is True
    assert observed["sft_config"]["gradient_checkpointing"] is True

    manifest = json.loads(
        (runs_root / "trl-bf16-fix" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "success"
    dtypes = manifest["parameter_dtypes"]
    assert dtypes["fp16_enabled"] is True
    assert dtypes["bf16_enabled"] is False
    assert dtypes["conversion_applied"] is True
    assert dtypes["converted_tensors"] == 1
    assert dtypes["converted_elements"] == 10_000
    assert dtypes["converted_from_dtypes"] == {"bfloat16": 1}
    assert dtypes["fp16_scaler_compatible"] is True
    assert dtypes["before"]["trainable_by_dtype"] == {"bfloat16": 1}
    assert dtypes["after"]["trainable_by_dtype"] == {"float32": 1}
    assert dtypes["after"]["frozen_by_dtype"] == {"bfloat16": 1, "uint8": 1}
    assert dtypes["after"]["quantized_by_dtype"] == {"uint8": 1}
