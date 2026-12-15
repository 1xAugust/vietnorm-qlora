"""CPU-only tests for Issue #12 untuned Qwen baseline runner and shared inference contract."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from scripts import prepare_data, run_baseline
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from vietnorm_qlora.benchmark_protocol import (
    freeze_benchmark_manifest,
    validate_benchmark_manifest_contract,
)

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
    transformers_version: str = "4.57.6",
    model_commit_hash: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    tokenizer_commit_hash: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    peak_alloc_mb: int = 1500,
    peak_res_mb: int = 2048,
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
        max_memory_allocated=lambda: peak_alloc_mb * 1024**2 if cuda_available else 0,
        max_memory_reserved=lambda: peak_res_mb * 1024**2 if cuda_available else 0,
    )

    captured: dict[str, object] = {"generate_calls": 0, "add_special_tokens_args": []}

    class FakeTokenizer:
        def __init__(self):
            # Matches Qwen/Qwen2.5-1.5B-Instruct tokenizer_config.json
            self.pad_token = "<|endoftext|>"
            self.eos_token = "<|im_end|>"
            self.bos_token = None
            self.pad_token_id = 151643
            self.eos_token_id = 151645
            self.bos_token_id = 151643
            self.padding_side = "right"
            self.init_kwargs = {"_commit_hash": tokenizer_commit_hash}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False
            assert add_generation_prompt is True
            assert len(messages) == 2 and messages[0]["role"] == "system"
            return f"<|sys|>{messages[0]['content']}<|user|>{messages[1]['content']}<|assistant|>"

        def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=True):
            assert self.padding_side == "left"
            assert add_special_tokens is False
            captured["add_special_tokens_args"].append(add_special_tokens)
            captured.setdefault("prompts", []).extend(prompts)
            self._last_prompts = list(prompts)

            # Variable length left-padded sequences using prompt index/content length
            raw_seqs: list[list[int]] = []
            for p in prompts:
                user_part = p.split("<|user|>", 1)[1].split("<|assistant|>", 1)[0]
                raw_seqs.append([1_000_000 + (i % 50) for i in range(max(2, len(user_part)))])
            max_w = max(len(s) for s in raw_seqs)
            padded_ids: list[list[int]] = []
            masks: list[list[int]] = []
            for s in raw_seqs:
                pad_n = max_w - len(s)
                padded_ids.append(([self.pad_token_id] * pad_n) + s)
                masks.append(([0] * pad_n) + ([1] * len(s)))
            self._last_padded_ids = padded_ids
            self._last_masks = masks
            return _FakeBatch(
                {
                    "input_ids": _FakeTensorList(padded_ids),
                    "attention_mask": _FakeTensorList(masks),
                }
            )

        def decode(self, tokens, skip_special_tokens=True):
            return "".join(
                chr(t) for t in tokens if 32 <= t < 1_000_000 and t not in (151643, 151645)
            )

    class FakeModel:
        def __init__(self):
            self.device = "cuda:0"
            self.config = types.SimpleNamespace(_commit_hash=model_commit_hash)
            # Matches Qwen/Qwen2.5-1.5B-Instruct generation_config.json @ 989aa79
            self.generation_config = types.SimpleNamespace(
                bos_token_id=151643,
                pad_token_id=151643,
                eos_token_id=[151645, 151643],
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.1,
                transformers_version="4.37.0",
            )

        def eval(self):
            captured["eval_called"] = True

        def generate(self, **kwargs):
            assert "input_ids" in kwargs and "attention_mask" in kwargs
            assert kwargs["input_ids"].shape == kwargs["attention_mask"].shape
            assert kwargs["eos_token_id"] == [151645, 151643]
            captured["generate_calls"] = int(captured["generate_calls"]) + 1
            captured["generate_kwargs"] = {
                k: v for k, v in kwargs.items() if k not in ("input_ids", "attention_mask")
            }
            if fail_after_batches is not None and captured["generate_calls"] > fail_after_batches:
                raise RuntimeError("Simulated mid-inference failure")
            prompts = tok_instance._last_prompts
            padded_ids = tok_instance._last_padded_ids
            out_rows = []
            for p_text, p_ids in zip(prompts, padded_ids):
                user_text = p_text.split("<|user|>", 1)[1].split("<|assistant|>", 1)[0]
                if calls_counter is not None:
                    calls_counter.append(user_text)
                pred_text = user_text.replace("mik", "mình").replace("ko", "không")
                # Append real special EOS at end (skipped by decode with skip_special_tokens=True)
                out_rows.append(list(p_ids) + [ord(c) for c in pred_text] + [151645])
            return out_rows

    tok_instance = FakeTokenizer()

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = transformers_version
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
        # Intentionally varying string lengths to exercise left padding + slicing in batches
        {"original": "mik vui", "normalized": "mình vui", "type": "test"},
        {"original": "ko sao đâu bạn ơi", "normalized": "không sao đâu bạn ơi", "type": "test"},
        {"original": "mik đi học nha", "normalized": "mình đi học nha", "type": "test"},
        {"original": "ko có gì", "normalized": "không có gì", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="fake-rev-b12"))
    data_dir = tmp_path / "data"
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(data_dir)]) == 0
    bm_path = tmp_path / "benchmark_manifest.json"
    freeze_benchmark_manifest(data_dir, out_path=bm_path)
    return data_dir, bm_path


def test_committed_frozen_benchmark_manifest_and_exp14_config_valid():
    repo_root = Path(__file__).resolve().parents[1]
    bm_path = repo_root / "benchmarks" / "v1-l4" / "benchmark_manifest.json"
    exp14_path = repo_root / "benchmarks" / "v1-l4" / "experiment_14_config.json"
    assert bm_path.is_file()
    assert exp14_path.is_file()

    bm_bytes = bm_path.read_bytes()
    assert b"\r\n" not in bm_bytes
    expected_sha = "9FA52B94BCDC40531A6B1561C47D86BA602438557915E31EE7FDF83C8758778F"
    assert hashlib.sha256(bm_bytes).hexdigest().upper() == expected_sha

    bm = json.loads(bm_bytes.decode("utf-8"))
    validate_benchmark_manifest_contract(bm)
    assert bm["splits"]["dev"]["count"] == 1050
    assert bm["splits"]["test"]["count"] == 1045

    exp14 = json.loads(exp14_path.read_text(encoding="utf-8"))
    assert exp14["benchmark_manifest_sha256"] == expected_sha
    assert exp14["data"]["subset_sizes"] == [1000, 3000, 5000]
    assert exp14["data"]["dev_count"] == 1050
    assert exp14["data"]["test_count"] == 1045
    assert exp14["checkpoint_selection_rule"]["selection_split"] == "dev"
    assert exp14["checkpoint_selection_rule"]["forbid_test_tuning"] is True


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


def test_qwen_baseline_single_run_locks_inference_contract_and_multi_eos(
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
    assert captured["add_special_tokens_args"] == [False, False]
    assert captured["generate_kwargs"]["do_sample"] is False
    assert captured["generate_kwargs"]["num_beams"] == 1
    assert captured["generate_kwargs"]["max_new_tokens"] == 256
    assert captured["generate_kwargs"]["eos_token_id"] == [151645, 151643]
    assert captured["generate_kwargs"]["pad_token_id"] == 151643
    assert captured["generate_kwargs"]["temperature"] is None
    assert captured["generate_kwargs"]["top_p"] is None
    assert captured["generate_kwargs"]["top_k"] is None
    assert captured["eval_called"] is True

    assert summary["count"] == 4
    assert summary["baseline_name"] == "qwen25_15b_untuned_nf4"
    assert summary["err_metrics"]["err"] > 0

    pred_lines = [
        json.loads(line)
        for line in (out_dir / "baseline_predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [r["prediction"] for r in pred_lines] == [
        "mình vui",
        "không sao đâu bạn ơi",
        "mình đi học nha",
        "không có gì",
    ]

    manifest = json.loads((out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success"
    assert manifest["model"]["lora_adapter"] is None
    assert manifest["generation_config_raw"]["eos_token_id"] == [151645, 151643]
    assert manifest["generation_config_effective"]["eos_token_id"] == [151645, 151643]
    assert manifest["generation_config_effective"]["tokenize_add_special_tokens"] is False
    assert manifest["generation_config_effective"]["padding_side"] == "left"
    assert manifest["quantization_config"]["matches_qlora_base_quantization"] is True
    assert manifest["memory"]["peak_allocated_mb"] == 1500.0
    assert manifest["timing"]["inference_seconds"] >= 0
    raw_meta = (out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8") + (
        out_dir / "baseline_summary.json"
    ).read_text(encoding="utf-8")
    assert "mik vui" not in raw_meta
    assert "không sao đâu bạn ơi" not in raw_meta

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


def test_qwen_baseline_safe_resume_preserves_provenance_and_rejects_mismatches(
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

    # Interrupted run fails after 1st batch (writes 2 of 4 rows) with higher initial peak VRAM
    resumed_dir = tmp_path / "resumed_run"
    _install_fake_inference_stack(
        monkeypatch, cuda_available=True, fail_after_batches=1, peak_alloc_mb=1800, peak_res_mb=2400
    )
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
    original_started_at = failed_m["timing"]["started_at"]

    # Reject mismatched batch_size on resume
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
                "4",
                "--resume",
                "--out",
                str(resumed_dir),
            ]
        )
        == 2
    )

    # Reject changed transformers package version on resume
    _install_fake_inference_stack(monkeypatch, cuda_available=True, transformers_version="4.58.0")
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
        == 2
    )
    # Restore clean failed_m state on disk so failed_m checksum remains valid for real resume
    (resumed_dir / "baseline_run_manifest.json").write_text(
        json.dumps(failed_m, indent=2), encoding="utf-8"
    )

    # Valid resume executes ONLY remaining 2 rows and preserves prior segment provenance & max peak VRAM
    generated_on_resume: list[str] = []
    _install_fake_inference_stack(
        monkeypatch,
        cuda_available=True,
        calls_counter=generated_on_resume,
        peak_alloc_mb=1500,
        peak_res_mb=2048,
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
    assert generated_on_resume == ["mik đi học nha", "ko có gì"]
    assert (resumed_dir / "baseline_summary.json").read_bytes() == (
        full_dir / "baseline_summary.json"
    ).read_bytes()
    resumed_m = json.loads((resumed_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert resumed_m["resumed_from_existing"] is True
    assert resumed_m["resumed_rows"] == 2
    assert resumed_m["timing"]["started_at"] == original_started_at
    assert resumed_m["timing"]["resumed_at"] is not None
    assert resumed_m["memory"]["peak_allocated_mb"] == 1800.0
    assert resumed_m["memory"]["peak_reserved_mb"] == 2400.0
    assert len(resumed_m["resume_history"]) == 1
    assert resumed_m["resume_history"][0]["status"] == "failed"


def test_qwen_baseline_resume_rejects_partial_checksum_and_git_mismatch(
    frozen_test_bundle, tmp_path, monkeypatch
):
    data_dir, bm_path = frozen_test_bundle
    out_dir = tmp_path / "tamper_resume"
    _install_fake_inference_stack(monkeypatch, cuda_available=True, fail_after_batches=1)
    with pytest.raises(RuntimeError):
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
                str(out_dir),
            ]
        )

    # Tamper partial predictions line without changing valid schema/IDs
    preds_path = out_dir / "baseline_predictions.jsonl"
    orig_lines = preds_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(orig_lines[0])
    first["prediction"] = "tampered prediction"
    preds_path.write_text(json.dumps(first) + "\n" + orig_lines[1] + "\n", encoding="utf-8")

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
                "--resume",
                "--out",
                str(out_dir),
            ]
        )
        == 2
    )

    # Restore exact predictions, then tamper git commit_sha in manifest -> rejected
    preds_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
    manifest_path = out_dir / "baseline_run_manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["git"]["commit_sha"] = "0" * 40
    manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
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
                str(out_dir),
            ]
        )
        == 2
    )


def test_qwen_baseline_evaluation_only_resume_preserves_inference_provenance_without_gpu(
    frozen_test_bundle, tmp_path, monkeypatch
):
    data_dir, bm_path = frozen_test_bundle
    out_dir = tmp_path / "eval_fail_run"
    _install_fake_inference_stack(monkeypatch, cuda_available=True)

    # Simulate failure right when evaluation starts AFTER all 4 predictions finished
    monkeypatch.setattr(
        "vietnorm_qlora.baseline_runner.evaluate_against_protocol",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated eval crash")),
    )
    with pytest.raises(RuntimeError, match="Simulated eval crash"):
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
                str(out_dir),
            ]
        )

    failed_m = json.loads((out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert failed_m["status"] == "failed"
    assert failed_m["predictions_sha256"] is not None
    orig_model_rev = failed_m["model"]["resolved_model_revision"]
    orig_inf_s = failed_m["timing"]["inference_seconds"]
    assert orig_model_rev is not None and orig_inf_s is not None

    # Now resume with NO GPU / NO heavy model loading needed!
    monkeypatch.undo()
    attempted: list[str] = []
    real_import = __import__

    def _block_heavy(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if top in _BLOCKED_HEAVY:
            attempted.append(top)
            raise AssertionError(f"Should not import {top} during evaluation-only resume")
        return real_import(name, globals, locals, fromlist, level)

    for mod in list(sys.modules):
        if mod.split(".")[0] in _BLOCKED_HEAVY:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr("builtins.__import__", _block_heavy)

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
            "--resume",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert attempted == []
    done_m = json.loads((out_dir / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    assert done_m["status"] == "success"
    assert done_m["model"]["resolved_model_revision"] == orig_model_rev
    assert done_m["timing"]["inference_seconds"] == orig_inf_s
    assert done_m["memory"]["peak_allocated_mb"] == 1500.0
    assert done_m["generation_config_effective"]["eos_token_id"] == [151645, 151643]
    assert len(done_m["resume_history"]) == 1
