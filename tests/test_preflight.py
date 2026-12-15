"""CPU-only tests for Issue #9 QLoRA environment lock and preflight checks."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, train_qlora
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from tests.test_training_gate import ROWS, run_without_heavy_modules, train_args
from vietnorm_qlora import preflight

ROOT = Path(__file__).resolve().parents[1]


def _make_valid_modules(*, cuda_available: bool = True, legacy_trl: bool = False):
    modules: dict[str, types.ModuleType] = {}

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.8.0"
    torch_mod.float16 = "float16"
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
    )
    modules["torch"] = torch_mod

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "4.57.6"

    def BitsAndBytesConfig(
        *,
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=None,
    ):
        return None

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(*args, quantization_config=None, device_map=None, revision=None):
            raise AssertionError("from_pretrained must not be called in preflight")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, revision=None):
            raise AssertionError("from_pretrained must not be called in preflight")

    transformers_mod.BitsAndBytesConfig = BitsAndBytesConfig
    transformers_mod.AutoModelForCausalLM = AutoModelForCausalLM
    transformers_mod.AutoTokenizer = AutoTokenizer
    modules["transformers"] = transformers_mod

    peft_mod = types.ModuleType("peft")
    peft_mod.__version__ = "0.18.1"

    def LoraConfig(
        *,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    ):
        return None

    peft_mod.LoraConfig = LoraConfig
    modules["peft"] = peft_mod

    trl_mod = types.ModuleType("trl")
    trl_mod.__version__ = "0.12.0" if legacy_trl else "0.29.1"

    if legacy_trl:

        def SFTConfig(*, output_dir="", num_train_epochs=2, max_seq_length=512):
            return None
    else:

        def SFTConfig(
            *,
            output_dir="",
            num_train_epochs=2,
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
            logging_nan_inf_filter=True,
            max_steps=-1,
            report_to="none",
            seed=42,
        ):
            return None

    def SFTTrainer(
        *,
        model=None,
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        peft_config=None,
    ):
        return None

    trl_mod.SFTConfig = SFTConfig
    trl_mod.SFTTrainer = SFTTrainer
    modules["trl"] = trl_mod

    for name, ver in (
        ("datasets", "4.8.5"),
        ("accelerate", "1.10.1"),
        ("bitsandbytes", "0.49.2"),
        ("sentencepiece", "0.2.1"),
    ):
        mod = types.ModuleType(name)
        mod.__version__ = ver
        if name == "datasets":
            mod.load_dataset = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("load_dataset must not be called in preflight")
            )
        modules[name] = mod

    return modules


@pytest.fixture
def audited_dir(tmp_path, monkeypatch):
    install_fake_datasets(monkeypatch, FakeDataset(ROWS))
    assert (
        prepare_data.main(
            ["--source", "hf", "--audit", "--max-train", "1", "--output-dir", str(tmp_path)]
        )
        == 0
    )
    return tmp_path


def test_colab_t4_reference_env_files_are_consistent_and_verified():
    spec = json.loads((ROOT / "envs" / "colab-t4.json").read_text(encoding="utf-8"))
    assert spec["verified_on_colab_t4"] is True
    assert spec["verification_scope"] == "reference_smoke_only_not_all_runtimes"
    assert spec["smoke_verification"]["run_id"] == "t4-smoke-20261214T153128Z-df9c2a"
    assert spec["smoke_verification"]["commit_sha"] == "18fb2ce4de81c5c39724ea9b2885d4d1cb8acd46"
    assert spec["is_strict_transitive_lockfile"] is False
    assert "preinstalled" in spec["colab_torch_policy"].lower()
    assert spec["base_model"]["identifier"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert len(spec["base_model"]["recommended_revision"]) == 40
    reqs = (ROOT / "envs" / "colab-t4-requirements.txt").read_text(encoding="utf-8")
    for pkg, ver in spec["packages"].items():
        assert f"{pkg}=={ver}" in reqs


def test_preflight_refuses_unaudited_data_before_importing_gpu_libs(audited_dir, capsys):
    (audited_dir / "manifest.json").unlink()
    result, attempts = run_without_heavy_modules(train_args(audited_dir, "--preflight"))
    assert result == 2
    assert attempts == []
    assert "Data gate refused" in capsys.readouterr().err


def test_preflight_ready_on_valid_fake_t4_without_model_or_dataset_download(
    audited_dir, monkeypatch, capsys
):
    fake_mods = _make_valid_modules(cuda_available=True)
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    code = train_qlora.main(
        train_args(
            audited_dir,
            "--preflight",
            "--model-revision",
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "READY"
    assert report["verified_on_colab_t4"] is True
    assert report["reference_recipe_verified_on_colab_t4"] is True
    assert report["current_runtime_preflight_passed"] is True
    # Fake runtime uses torch==2.8.0 (and host python), so it does not claim exact verified smoke env match
    assert report["current_runtime_matches_verified_smoke"] is False
    assert report["cuda_available"] is True
    assert report["gpu_name"] == "Tesla T4"
    assert report["model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert report["model_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert report["api_errors"] == []


def test_preflight_reports_missing_cuda_and_missing_packages(audited_dir, monkeypatch, capsys):
    fake_mods = _make_valid_modules(cuda_available=False)
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    code = train_qlora.main(train_args(audited_dir, "--preflight"))
    assert code == 2
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["status"] == "FAIL"
    assert report["cuda_available"] is False
    assert "CUDA GPU not detected" in out.err

    # Missing package branch
    code_missing, rep_missing = preflight.run_preflight(
        audited_dir / "train.jsonl",
        audited_dir / "dev.jsonl",
        import_fn=lambda name: (_ for _ in ()).throw(ImportError(name)),
    )
    assert code_missing == 2
    assert set(rep_missing["missing_packages"]) == set(preflight.TRAIN_PACKAGES)


def test_preflight_detects_legacy_trl_api_incompatibility(audited_dir, monkeypatch):
    fake_mods = _make_valid_modules(cuda_available=True, legacy_trl=True)
    code, report = preflight.run_preflight(
        audited_dir / "train.jsonl",
        audited_dir / "dev.jsonl",
        import_fn=lambda name: fake_mods[name],
    )
    assert code == 2
    assert any(
        "max_length" in err and "completion_only_loss" in err for err in report["api_errors"]
    )


def test_preflight_flags_truncation_risk_without_leaking_text(tmp_path, monkeypatch):
    secret_word = "BiMatDaiNgoaiNguong"
    long_text = (f"{secret_word} " * 260).strip()
    rows = [
        {"original": long_text, "normalized": long_text, "type": "train"},
        {"original": "dev câu ngắn", "normalized": "dev câu ngắn", "type": "dev"},
        {"original": "test câu ngắn", "normalized": "test câu ngắn", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(tmp_path)]) == 0
    fake_mods = _make_valid_modules(cuda_available=True)
    code, report = preflight.run_preflight(
        tmp_path / "train.jsonl",
        tmp_path / "dev.jsonl",
        import_fn=lambda name: fake_mods[name],
    )
    assert code == 0
    risk = report["truncation_risk"]
    assert risk["method"] == "char_and_whitespace_heuristic_not_tokenizer"
    assert "AutoTokenizer" in risk["note"]
    assert risk["at_risk_total"] == 1
    assert risk["warnings"]
    assert secret_word not in json.dumps(report, ensure_ascii=False)


def test_model_revision_is_forwarded_without_changing_defaults(audited_dir, tmp_path, monkeypatch):
    fake_mods = _make_valid_modules(cuda_available=True)
    captured = {}

    class FakeDatasetObj(dict):
        pass

    fake_mods["datasets"].load_dataset = lambda kind, data_files: FakeDatasetObj(
        train="tr", validation="va"
    )

    def fake_model(model_id, **kw):
        captured["model"] = (model_id, kw)
        return types.SimpleNamespace(config=types.SimpleNamespace(use_cache=True))

    def fake_tok(model_id, **kw):
        captured["tok"] = (model_id, kw)
        return types.SimpleNamespace(
            pad_token=None, eos_token="</s>", save_pretrained=lambda out: None
        )

    fake_mods["transformers"].AutoModelForCausalLM.from_pretrained = fake_model
    fake_mods["transformers"].AutoTokenizer.from_pretrained = fake_tok
    fake_mods["trl"].SFTConfig = lambda **kw: captured.setdefault("sft_cfg", kw)
    fake_mods["peft"].LoraConfig = lambda **kw: captured.setdefault("lora_cfg", kw)
    fake_mods["trl"].SFTTrainer = lambda **kw: types.SimpleNamespace(
        train=lambda: None, save_model=lambda out: None
    )

    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    runs_out = tmp_path / "runs_out"
    assert (
        train_qlora.main(
            train_args(
                audited_dir,
                "--out",
                str(runs_out),
                "--run-id",
                "rev-check",
                "--model-revision",
                rev,
            )
        )
        == 0
    )
    assert captured["model"][0] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert captured["model"][1]["revision"] == rev
    assert captured["tok"][1]["revision"] == rev
    assert captured["sft_cfg"]["max_length"] == 512
    assert captured["sft_cfg"]["completion_only_loss"] is True
    assert captured["sft_cfg"]["output_dir"] == str(runs_out / "rev-check")
    assert captured["lora_cfg"]["r"] == 16


def test_preflight_accepts_l4_v1_pass_with_warnings_and_refuses_tampered_gate(
    tmp_path, monkeypatch
):
    rows = [
        {"original": "câu huấn luyện riêng biệt", "normalized": "đích train", "type": "train"},
        {"original": "một câu khá dài trong dev 01", "normalized": "đích dev", "type": "dev"},
        {"original": "một câu khá dài trong dev 02", "normalized": "đích test", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(tmp_path)]) == 0
    fake_mods = _make_valid_modules(cuda_available=True)
    code, report = preflight.run_preflight(
        tmp_path / "train.jsonl",
        tmp_path / "dev.jsonl",
        import_fn=lambda name: fake_mods[name],
    )
    assert code == 0
    assert report["data_gate"] == "PASS"
    assert report["audit_policy_version"] == "l4-v1"
    assert report["data_audit_status"] == "PASS_WITH_WARNINGS"

    # Tampered policy must fail gate before importing any heavy module
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    manifest["data_leakage_audit"]["audit_policy_version"] = "l4-v0"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result, attempts = run_without_heavy_modules(train_args(tmp_path, "--preflight"))
    assert result == 2
    assert attempts == []


def test_preflight_checks_runtime_package_versions_against_reference(audited_dir):
    # Compatible Colab preinstalled torch (within [2.5.0, 2.10.0) but != 2.8.0) warns, stays READY
    mods_warn = _make_valid_modules(cuda_available=True)
    mods_warn["torch"].__version__ = "2.6.0+cu124"
    code_warn, rep_warn = preflight.run_preflight(
        audited_dir / "train.jsonl",
        audited_dir / "dev.jsonl",
        import_fn=lambda name: mods_warn[name],
    )
    assert code_warn == 0
    assert rep_warn["packages"]["torch"] == "2.6.0+cu124"
    assert any("torch==2.6.0+cu124" in w for w in rep_warn["version_warnings"])
    assert rep_warn["version_errors"] == []

    # Out-of-range version (e.g. transformers 5.0.0) fails cleanly with version_errors
    mods_bad = _make_valid_modules(cuda_available=True)
    mods_bad["transformers"].__version__ = "5.0.0"
    code_bad, rep_bad = preflight.run_preflight(
        audited_dir / "train.jsonl",
        audited_dir / "dev.jsonl",
        import_fn=lambda name: mods_bad[name],
    )
    assert code_bad == 2
    assert any("transformers==5.0.0" in e for e in rep_bad["version_errors"])
