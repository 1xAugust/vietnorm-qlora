"""CPU-only tests for Issue #15 adapter evaluation runner, provenance checks, and error buckets."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from scripts import eval_adapter, prepare_data
from tests.test_baseline_runner import _FakeBatch, _FakeTensorList
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from vietnorm_qlora.benchmark_protocol import freeze_benchmark_manifest

_BLOCKED_HEAVY = frozenset(
    {"torch", "transformers", "datasets", "peft", "trl", "accelerate", "bitsandbytes"}
)


def _make_fake_adapter_dir(
    root: Path,
    *,
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    weights_bytes: bytes = b"fake-safetensors-1000",
) -> tuple[Path, str]:
    ad_dir = root / "selected_adapter"
    ad_dir.mkdir(parents=True, exist_ok=True)
    st = ad_dir / "adapter_model.safetensors"
    st.write_bytes(weights_bytes)
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model, "r": 16}) + "\n",
        encoding="utf-8",
    )
    return ad_dir, hashlib.sha256(st.read_bytes()).hexdigest()


def _install_fake_peft_eval_stack(
    monkeypatch,
    *,
    cuda_available: bool = True,
    fail_after_batches: int | None = None,
    calls_counter: list[str] | None = None,
):
    captured: dict[str, object] = {
        "generate_calls": 0,
        "add_special_tokens_args": [],
        "empty_cache_calls": 0,
    }

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.9.0+cu126"
    torch_mod.float16 = "float16"
    torch_mod.version = types.SimpleNamespace(cuda="12.6" if cuda_available else None)
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: "Tesla T4",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1620 * 1024**2 if cuda_available else 0,
        max_memory_reserved=lambda: 2140 * 1024**2 if cuda_available else 0,
        empty_cache=lambda: captured.__setitem__(
            "empty_cache_calls", int(captured["empty_cache_calls"]) + 1
        ),
    )

    class FakeTokenizer:
        def __init__(self):
            self.pad_token = "<|endoftext|>"
            self.eos_token = "<|im_end|>"
            self.pad_token_id = 151643
            self.eos_token_id = 151645
            self.bos_token_id = 151643
            self.padding_side = "right"
            self.init_kwargs = {"_commit_hash": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            assert len(messages) == 2 and messages[0]["role"] == "system"
            return f"<|sys|>{messages[0]['content']}<|user|>{messages[1]['content']}<|assistant|>"

        def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=True):
            assert self.padding_side == "left"
            assert add_special_tokens is False
            captured["add_special_tokens_args"].append(add_special_tokens)
            self._last_prompts = list(prompts)
            raw_seqs = []
            for p in prompts:
                user_part = p.split("<|user|>", 1)[1].split("<|assistant|>", 1)[0]
                raw_seqs.append([1_000_000 + (i % 50) for i in range(max(2, len(user_part)))])
            max_w = max(len(s) for s in raw_seqs)
            padded_ids, masks = [], []
            for s in raw_seqs:
                pad_n = max_w - len(s)
                padded_ids.append(([self.pad_token_id] * pad_n) + s)
                masks.append(([0] * pad_n) + ([1] * len(s)))
            self._last_padded_ids = padded_ids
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

    tok_instance = FakeTokenizer()

    class FakeBaseModel:
        def __init__(self):
            self.device = "cuda:0"
            self.config = types.SimpleNamespace(
                _commit_hash="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
            )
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

    class FakePeftWrapped:
        def __init__(self, base, ad_path):
            self.base = base
            self.ad_path = ad_path
            self.device = base.device
            self.generation_config = base.generation_config

        def eval(self):
            captured["eval_called"] = True

        def generate(self, **kwargs):
            assert kwargs["eos_token_id"] == [151645, 151643]
            assert kwargs["do_sample"] is False
            captured["generate_calls"] = int(captured["generate_calls"]) + 1
            if fail_after_batches is not None and captured["generate_calls"] > fail_after_batches:
                raise RuntimeError("Simulated mid-adapter-eval failure")
            out_rows = []
            for p_text, p_ids in zip(tok_instance._last_prompts, tok_instance._last_padded_ids):
                user_text = p_text.split("<|user|>", 1)[1].split("<|assistant|>", 1)[0]
                if calls_counter is not None:
                    calls_counter.append(user_text)
                pred_text = user_text.replace("mik", "mình").replace("ko", "không")
                out_rows.append(list(p_ids) + [ord(c) for c in pred_text] + [151645])
            return out_rows

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "4.57.6"
    transformers_mod.BitsAndBytesConfig = lambda **kw: captured.setdefault("bnb_cfg", kw)
    transformers_mod.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda model_id, revision=None: (
            captured.__setitem__("tok_from_pretrained", (model_id, revision)) or tok_instance
        )
    )
    transformers_mod.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda model_id, **kw: (
            captured.__setitem__("base_from_pretrained", (model_id, kw)) or FakeBaseModel()
        )
    )

    peft_mod = types.ModuleType("peft")
    peft_mod.__version__ = "0.18.1"

    class PeftModel:
        @staticmethod
        def from_pretrained(base, ad_path):
            captured["peft_from_pretrained"] = ad_path
            return FakePeftWrapped(base, ad_path)

    peft_mod.PeftModel = PeftModel

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    for mod_name in ("datasets", "trl", "accelerate", "bitsandbytes", "sentencepiece"):
        mod = types.ModuleType(mod_name)
        mod.__version__ = "1.0.0"
        monkeypatch.setitem(sys.modules, mod_name, mod)
    return captured


@pytest.fixture
def frozen_eval_bundle(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko bt", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup", "normalized": "bạn ơi giúp", "type": "train"},
        {"original": "dev ok rồi", "normalized": "dev ok rồi", "type": "dev"},
        {"original": "mik vui lắm", "normalized": "mình vui lắm", "type": "test"},
        {"original": "ko sao đâu bạn ơi", "normalized": "không sao đâu bạn ơi", "type": "test"},
        {"original": "câu chuẩn 123!", "normalized": "câu chuẩn 123!", "type": "test"},
        {"original": "bn ơi mik mệt", "normalized": "bạn ơi mình mệt", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="fake-rev-e15"))
    data_dir = tmp_path / "data"
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(data_dir)]) == 0
    bm_path = tmp_path / "benchmark_manifest.json"
    freeze_benchmark_manifest(data_dir, out_path=bm_path)
    return data_dir, bm_path


def test_committed_selected_adapters_registry_matches_frozen_manifest():
    repo_root = Path(__file__).resolve().parents[1]
    reg_path = repo_root / "benchmarks" / "v1-l4" / "selected_adapters_1k_3k_5k.json"
    assert reg_path.is_file()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["benchmark_manifest_sha256"] == (
        "9FA52B94BCDC40531A6B1561C47D86BA602438557915E31EE7FDF83C8758778F"
    )
    assert reg["adapters"]["1000"]["selected_checkpoint_dir"] == "checkpoint-250"
    assert reg["adapters"]["3000"]["selected_checkpoint_dir"] == "checkpoint-750"
    assert reg["adapters"]["5000"]["selected_checkpoint_dir"] == "checkpoint-1250"
    assert (
        reg["adapters"]["1000"]["adapter_model_safetensors_sha256"]
        == "ca4fd3a2c53b379c2e26c1c6305767214e4560589d6ebac23eabea846e7fde93"
    )
    assert (
        reg["adapters"]["3000"]["adapter_model_safetensors_sha256"]
        == "966de028c80ca35d4e9648811a2e7cbba17f6b090d81c89abda8193425a3c9c8"
    )
    assert (
        reg["adapters"]["5000"]["adapter_model_safetensors_sha256"]
        == "83290eb60e6a35855bb9cf2fbbd5f16c3cd4bb6beb596f4e11196d86517bbc29"
    )


def test_refuses_mismatched_adapter_sha_before_heavy_imports(
    frozen_eval_bundle, tmp_path, monkeypatch
):
    data_dir, bm_path = frozen_eval_bundle
    ad_dir, _ = _make_fake_adapter_dir(tmp_path)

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

    rc = eval_adapter.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(data_dir / "test.jsonl"),
            "--split",
            "test",
            "--subset-size",
            "1000",
            "--adapter-dir",
            str(ad_dir),
            "--expected-adapter-sha256",
            "0" * 64,
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2
    assert attempted == []


def test_eval_adapter_runs_shared_contract_cleans_gpu_and_recomputes(
    frozen_eval_bundle, tmp_path, monkeypatch, capsys
):
    data_dir, bm_path = frozen_eval_bundle
    ad_dir, ad_sha = _make_fake_adapter_dir(tmp_path)
    captured = _install_fake_peft_eval_stack(monkeypatch, cuda_available=True)
    out_dir = tmp_path / "eval_1k"

    rc = eval_adapter.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(data_dir / "test.jsonl"),
            "--split",
            "test",
            "--subset-size",
            "1000",
            "--adapter-dir",
            str(ad_dir),
            "--expected-adapter-sha256",
            ad_sha,
            "--batch-size",
            "2",
            "--run-id",
            "eval-1k-01",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["baseline_name"] == "qwen25_15b_qlora_1000"
    assert summary["count"] == 4
    assert captured["add_special_tokens_args"] == [False, False]
    assert captured["empty_cache_calls"] == 1
    assert captured["eval_called"] is True

    manifest = json.loads((out_dir / "adapter_eval_run_manifest.json").read_text(encoding="utf-8"))
    buckets = json.loads((out_dir / "adapter_error_buckets.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success"
    assert manifest["adapter"]["adapter_model_safetensors_sha256"] == ad_sha
    assert manifest["generation_config_effective"]["eos_token_id"] == [151645, 151643]
    assert buckets["exact_match_count"] == 3
    assert buckets["partial_fix_incomplete_count"] == 1  # "bn ơi mik mệt" -> "bn ơi mình mệt"
    # Zero raw ViLexNorm strings in manifest/summary/buckets
    raw_meta = (
        (out_dir / "adapter_eval_run_manifest.json").read_text(encoding="utf-8")
        + (out_dir / "adapter_eval_summary.json").read_text(encoding="utf-8")
        + (out_dir / "adapter_error_buckets.json").read_text(encoding="utf-8")
    )
    assert "mik vui lắm" not in raw_meta
    assert "bn ơi mik mệt" not in raw_meta

    # CPU-only recompute produces exact matching summary and error buckets
    rc2 = eval_adapter.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(data_dir / "test.jsonl"),
            "--split",
            "test",
            "--subset-size",
            "1000",
            "--recompute-from-predictions",
            str(out_dir / "adapter_predictions.jsonl"),
        ]
    )
    assert rc2 == 0
    recomputed = json.loads(capsys.readouterr().out)
    assert recomputed["summary"] == summary
    assert recomputed["error_buckets"] == buckets


def test_eval_adapter_safe_resume_and_rejects_tampered_adapter_or_eval_only_no_gpu(
    frozen_eval_bundle, tmp_path, monkeypatch
):
    data_dir, bm_path = frozen_eval_bundle
    ad_dir, ad_sha = _make_fake_adapter_dir(tmp_path)

    full_dir = tmp_path / "full_eval"
    _install_fake_peft_eval_stack(monkeypatch, cuda_available=True)
    assert (
        eval_adapter.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--subset-size",
                "1000",
                "--adapter-dir",
                str(ad_dir),
                "--batch-size",
                "2",
                "--out",
                str(full_dir),
            ]
        )
        == 0
    )

    # Interrupt after batch 1 (2/4 rows)
    res_dir = tmp_path / "resumed_eval"
    _install_fake_peft_eval_stack(monkeypatch, cuda_available=True, fail_after_batches=1)
    with pytest.raises(RuntimeError, match="Simulated mid-adapter-eval failure"):
        eval_adapter.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--subset-size",
                "1000",
                "--adapter-dir",
                str(ad_dir),
                "--batch-size",
                "2",
                "--out",
                str(res_dir),
            ]
        )

    # Reject changed adapter bytes on resume
    (ad_dir / "adapter_model.safetensors").write_bytes(b"tampered-weights")
    _install_fake_peft_eval_stack(monkeypatch, cuda_available=True)
    assert (
        eval_adapter.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--subset-size",
                "1000",
                "--adapter-dir",
                str(ad_dir),
                "--batch-size",
                "2",
                "--resume",
                "--out",
                str(res_dir),
            ]
        )
        == 2
    )

    # Restore exact adapter weights -> resume completes only remaining 2 rows and matches full run
    (ad_dir / "adapter_model.safetensors").write_bytes(b"fake-safetensors-1000")
    resumed_prompts: list[str] = []
    _install_fake_peft_eval_stack(monkeypatch, cuda_available=True, calls_counter=resumed_prompts)
    assert (
        eval_adapter.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--subset-size",
                "1000",
                "--adapter-dir",
                str(ad_dir),
                "--batch-size",
                "2",
                "--resume",
                "--out",
                str(res_dir),
            ]
        )
        == 0
    )
    assert resumed_prompts == ["câu chuẩn 123!", "bn ơi mik mệt"]
    assert (res_dir / "adapter_eval_summary.json").read_bytes() == (
        full_dir / "adapter_eval_summary.json"
    ).read_bytes()
    assert (res_dir / "adapter_error_buckets.json").read_bytes() == (
        full_dir / "adapter_error_buckets.json"
    ).read_bytes()


def test_verify_adapter_provenance_rejects_registry_dataset_mismatch_and_lora_config_drift(
    frozen_eval_bundle, tmp_path
):
    from vietnorm_qlora.adapter_evaluator import verify_adapter_provenance
    from vietnorm_qlora.audit import sha256_file
    from vietnorm_qlora.benchmark_protocol import BenchmarkProtocolError, _sha256_canonical

    data_dir, bm_path = frozen_eval_bundle
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    ad_dir, ad_sha = _make_fake_adapter_dir(tmp_path)

    bad_cfg = {
        "base_model_name_or_path": bm["base_model"]["identifier"],
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 32,
    }
    (ad_dir / "adapter_config.json").write_text(json.dumps(bad_cfg) + "\n", encoding="utf-8")
    with pytest.raises(BenchmarkProtocolError, match="LoRA rank r="):
        verify_adapter_provenance(
            ad_dir,
            subset_size=1000,
            benchmark_manifest=bm,
            expected_adapter_sha256=ad_sha,
        )

    # Restore valid config and verify dataset hash mismatch in registry is rejected
    valid_cfg = {
        "base_model_name_or_path": bm["base_model"]["identifier"],
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
    }
    (ad_dir / "adapter_config.json").write_text(json.dumps(valid_cfg) + "\n", encoding="utf-8")
    cfg_sha = sha256_file(ad_dir / "adapter_config.json")

    reg_path = tmp_path / "registry.json"
    registry = {
        "schema_version": "1",
        "benchmark_manifest_sha256": _sha256_canonical(bm).upper(),
        "base_model": dict(bm["base_model"]),
        "dataset": {
            "identifier": bm["data_manifest"]["dataset_identifier"],
            "revision": bm["data_manifest"]["dataset_revision"],
            "audit_policy_version": bm["data_manifest"]["audit_policy_version"],
            "dev_sha256": bm["splits"]["dev"]["sha256"],
            "test_sha256": "f" * 64,
        },
        "adapters": {
            "1000": {
                "run_id": "run-1k",
                "selected_checkpoint_dir": "checkpoint-250",
                "selected_step": 250,
                "train_sha256": "a" * 64,
                "adapter_model_safetensors_sha256": ad_sha,
                "adapter_config_json_sha256": cfg_sha,
            }
        },
    }
    reg_path.write_text(json.dumps(registry) + "\n", encoding="utf-8")
    with pytest.raises(BenchmarkProtocolError, match="dataset metadata/hashes"):
        verify_adapter_provenance(
            ad_dir,
            subset_size=1000,
            benchmark_manifest=bm,
            registry_path=reg_path,
        )


def test_recompute_rejects_tampered_compare_predictions_before_gpu(
    frozen_eval_bundle, tmp_path, monkeypatch
):
    from vietnorm_qlora.adapter_evaluator import recompute_adapter_evaluation_from_predictions
    from vietnorm_qlora.benchmark_protocol import BenchmarkProtocolError

    data_dir, bm_path = frozen_eval_bundle
    ad_dir, _ = _make_fake_adapter_dir(tmp_path)
    _install_fake_peft_eval_stack(monkeypatch, cuda_available=True)
    eval_dir = tmp_path / "eval_ok"
    assert (
        eval_adapter.main(
            [
                "--benchmark-manifest",
                str(bm_path),
                "--reference-split",
                str(data_dir / "test.jsonl"),
                "--split",
                "test",
                "--subset-size",
                "1000",
                "--adapter-dir",
                str(ad_dir),
                "--out",
                str(eval_dir),
            ]
        )
        == 0
    )

    preds_path = eval_dir / "adapter_predictions.jsonl"
    valid_rows = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines()]
    tampered_path = tmp_path / "tampered_compare.jsonl"
    tampered_rows = list(valid_rows)
    tampered_rows[1] = dict(tampered_rows[0])
    tampered_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tampered_rows) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(BenchmarkProtocolError):
        recompute_adapter_evaluation_from_predictions(
            benchmark_manifest_path=bm_path,
            reference_split_path=data_dir / "test.jsonl",
            predictions_path=preds_path,
            subset_size=1000,
            split="test",
            compare_predictions_path=tampered_path,
        )

    # Also rejected before GPU imports in full evaluation path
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

    rc = eval_adapter.main(
        [
            "--benchmark-manifest",
            str(bm_path),
            "--reference-split",
            str(data_dir / "test.jsonl"),
            "--split",
            "test",
            "--subset-size",
            "1000",
            "--adapter-dir",
            str(ad_dir),
            "--compare-predictions",
            str(tampered_path),
            "--out",
            str(tmp_path / "blocked_compare_out"),
        ]
    )
    assert rc == 2
    assert attempted == []
