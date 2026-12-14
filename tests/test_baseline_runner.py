"""CPU-only tests for Issue #12 untuned Qwen baseline runner (using fake model/tokenizer)."""
from __future__ import annotations

import json
import sys
import types

import pytest

from scripts import prepare_data, run_baseline
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from vietnorm_qlora.benchmark_protocol import freeze_benchmark_manifest

_BLOCKED_HEAVY = frozenset(
    {"torch", "transformers", "datasets", "peft", "trl", "accelerate", "bitsandbytes"}
)


class _FakeTensorList:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def __getitem__(self, idx: int) -> list[int]:
        return self.rows[idx]


class _FakeBatch(dict):
    def to(self, device):
        return self


def _install_fake_inference_stack(
    monkeypatch,
    *,
    cuda_available: bool = True,
    fail_after_batches: int | None = None,
    calls_counter: list[str] | None = None,
):
    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.9.0+cu126"
    torch_mod.float16 = "float16"
    torch_mod.version = types.SimpleNamespace(cuda="12.6" if cuda_available else None)
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1500 * 1024**2 if cuda_available else 0,
        max_memory_reserved=lambda: 2048 * 1024**2 if cuda_available else 0,
    )

    captured: dict[str, object] = {"generate_calls": 0}

    class FakeTokenizer:
        def __init__(self):
            self.pad_token = None
            self.eos_token = "</s>"
            self.pad_token_id = 0
            self.eos_token_id = 2
            self.padding_side = "right"
            self.init_kwargs = {"_commit_hash": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}

        @classmethod
        def from_pretrained(cls, model_id, revision=None):
            captured["tok_from_pretrained"] = (model_id, revision)
            return cls()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert len(messages) == 2 and messages[0]["role"] == "system"
            return messages[1]["content"]

        def __call__(self, prompts, return_tensors="pt", padding=True):
            assert self.padding_side == "left"
            captured.setdefault("prompts", []).extend(prompts)
            self._last_prompts = list(prompts)
            # Fixed prompt length 3 so generate slices seq[3:] cleanly
            return _FakeBatch({"input_ids": _FakeTensorList([[10, 11, 12] for _ in prompts])})

        def decode(self, tokens, skip_special_tokens=True):
            return "".join(chr(t) for t in tokens if t >= 32)

    class FakeModel:
        def __init__(self):
            self.device = "cuda:0"
            self.config = types.SimpleNamespace(
                _commit_hash="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
            )

        def eval(self):
            captured["eval_called"] = True

        def generate(self, **kwargs):
            captured["generate_calls"] = int(captured["generate_calls"]) + 1
            captured["generate_kwargs"] = {
                k: v for k, v in kwargs.items() if k != "input_ids"
            }
            if fail_after_batches is not None and captured["generate_calls"] > fail_after_batches:
                raise RuntimeError("Simulated mid-inference failure")
            prompts = tok_instance._last_prompts
            out_rows = []
            for idx, p_text in enumerate(prompts):
                if calls_counter is not None:
                    calls_counter.append(p_text)
                pred_text = p_text.replace("mik", "mình").replace("ko", "không")
                out_rows.append([10, 11, 12] + [ord(c) for c in pred_text])
            return out_rows

    tok_instance = FakeTokenizer()

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "4.57.6"
    transformers_mod.BitsAndBytesConfig = lambda **kw: captured.setdefault("bnb_cfg", kw)

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            captured["tok_from_pretrained"] = (model_id, revision)
            return tok_instance

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(model_id, **kw):
            captured["model_from_pretrained"] = (model_id, kw)
            return FakeModel()

    transformers_mod.AutoTokenizer = AutoTokenizer
    transformers_mod.AutoModelForCausalLM = AutoModelForCausalLM

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    for mod_name in ("datasets", "peft", "trl", "accelerate", "bitsandbytes", "sentencepiece"):
        mod = types.ModuleType(mod_name)
        mod.__version__ = "1.0.0"
        monkeypatch.setitem(sys.modules, mod_name, mod)
    return captured


@pytest.fixture
def frozen_test_bundle(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko biet", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup", "normalized": "bạn ơi giúp", "type": "train"},
        {"original": "dev câu mẫu", "normalized": "dev câu mẫu", "type": "dev"},
        {"original": "mik vui lắm", "normalized": "mình vui lắm", "type": "test"},
        {"original": "ko sao đâu", "normalized": "không sao đâu", "type": "test"},
        {"original": "mik đi học", "normalized": "mình đi học", "type": "test"},
        {"original": "ko có gì", "normalized": "không có gì", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="fake-rev-b12"))
    data_dir = tmp_path / "data"
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(data_dir)]) == 0
    bm_path = tmp_path / "benchmark_manifest.json"
    freeze_benchmark_manifest(data_dir, out_path=bm_path)
    return data_dir, bm_path


def test_refuses_tampered_split_before_heavy_imports(frozen_test_bundle, tmp_path, monkeypatch):
    data_dir, bm_path = frozen_test_bundle
    test_file = data_dir / "test.jsonl"
    test_file.write_bytes(test_file.read_bytes() + b"\n")

    attempted: list[str] = []
    real_import = __import__

    def _guard_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if top in _BLOCKED_HEAVY:
            attempted.append(top)
            raise AssertionError(f"Blocked heavy import {top}")
        return real_import(name, globals, locals, fromlist, level)

    for m in list(sys.modules):
        if m.split(".")[0] in _BLOCKED_HEAVY:
            monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.setattr("builtins.__import__", _guard_import)

    rc = run_baseline.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(test_file),
            "--split",
            "test",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2
    assert attempted == []


def test_qwen_baseline_single_run_locks_revision_generation_and_metrics(
    frozen_test_bundle, tmp_path, monkeypatch, capsys
):
    data_dir, bm_path = frozen_test_bundle
    captured = _install_fake_inference_stack(monkeypatch, cuda_available=True)
    out_dir = tmp_path / "qwen_base_run"

    rc = run_baseline.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(data_dir / "test.jsonl"),
            "--split",
            "test",
            "--batch-size",
            "2",
            "--run-id",
            "qwen-base-01",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)

    assert captured["tok_from_pretrained"] == (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    )
    model_id, m_kw = captured["model_from_pretrained"]
    assert model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert m_kw["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert captured["bnb_cfg"]["load_in_4bit"] is True
    assert captured["bnb_cfg"]["bnb_4bit_quant_type"] == "nf4"
    assert captured["generate_kwargs"]["do_sample"] is False
    assert captured["generate_kwargs"]["num_beams"] == 1
    assert captured["generate_kwargs"]["max_new_tokens"] == 256
    assert captured["eval_called"] is True

    assert summary["count"] == 4
    assert summary["baseline_name"] == "qwen25_15b_untuned_nf4"
    assert summary["err_metrics"]["err"] > 0

    manifest = json.loads((out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success"
    assert manifest["model"]["lora_adapter"] is None
    assert manifest["quantization_config"]["matches_qlora_base_quantization"] is True
    assert manifest["memory"]["peak_allocated_mb"] == 1500.0
    assert manifest["timing"]["inference_seconds"] >= 0
    # Zero raw ViLexNorm/test text inside manifest or summary
    raw_meta = (out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8") + (
        out_dir / "baseline_summary.json"
    ).read_text(encoding="utf-8")
    assert "mik vui lắm" not in raw_meta
    assert "không sao đâu" not in raw_meta

    # Completed run cannot be overwritten even with --resume
    assert (
        run_baseline.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--resume",
                "--out",
                str(out_dir),
            ]
        )
        == 2
    )


def test_qwen_baseline_safe_resume_avoids_duplicates_and_matches_full_run(
    frozen_test_bundle, tmp_path, monkeypatch
):
    data_dir, bm_path = frozen_test_bundle

    # Full baseline run for comparison
    full_dir = tmp_path / "full_run"
    _install_fake_inference_stack(monkeypatch, cuda_available=True)
    assert (
        run_baseline.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--batch-size",
                "2",
                "--out",
                str(full_dir),
            ]
        )
        == 0
    )

    # Interrupted run fails after 1st batch (writes 2 of 4 rows)
    resumed_dir = tmp_path / "resumed_run"
    _install_fake_inference_stack(monkeypatch, cuda_available=True, fail_after_batches=1)
    with pytest.raises(RuntimeError, match="Simulated mid-inference failure"):
        run_baseline.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--batch-size",
                "2",
                "--out",
                str(resumed_dir),
            ]
        )
    failed_m = json.loads((resumed_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert failed_m["status"] == "failed"

    # Resume executes ONLY remaining 2 rows without duplicating the first 2 rows
    generated_on_resume: list[str] = []
    _install_fake_inference_stack(
        monkeypatch, cuda_available=True, calls_counter=generated_on_resume
    )
    assert (
        run_baseline.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--batch-size",
                "2",
                "--resume",
                "--out",
                str(resumed_dir),
            ]
        )
        == 0
    )
    assert generated_on_resume == ["mik đi học", "ko có gì"]
    assert (resumed_dir / "baseline_summary.json").read_bytes() == (
        full_dir / "baseline_summary.json"
    ).read_bytes()
    resumed_m = json.loads((resumed_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert resumed_m["resumed_from_existing"] is True
    assert resumed_m["resumed_rows"] == 2
