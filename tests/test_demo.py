"""CPU-only tests for Issue #19 Gradio demo validation, provenance guards, and fake inference."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from tests.test_baseline_runner import _FakeBatch, _FakeTensorList
from vietnorm_qlora import demo, run_demo_cli

REPO_ROOT = Path(__file__).resolve().parents[1]
BM_PATH = REPO_ROOT / "benchmarks" / "v1-l4" / "benchmark_manifest.json"
REG_PATH = REPO_ROOT / "benchmarks" / "v1-l4" / "selected_adapters_1k_3k_5k.json"


def _make_locked_fake_adapter_root(tmp_path: Path) -> Path:
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    root = tmp_path / "adapters"
    bm = json.loads(BM_PATH.read_text(encoding="utf-8"))
    base_id = bm["base_model"]["identifier"]
    for size in ("1000", "3000", "5000"):
        ad_dir = root / size
        ad_dir.mkdir(parents=True, exist_ok=True)
        # Create fake files matching registry length check? No — override registry hashes in test helper!
        (ad_dir / "adapter_model.safetensors").write_bytes(f"fake-weights-{size}".encode("utf-8"))
        (ad_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": base_id,
                    "peft_type": "LORA",
                    "r": 16,
                    "lora_alpha": 32,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        st_sha = hashlib.sha256((ad_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        cfg_sha = hashlib.sha256((ad_dir / "adapter_config.json").read_bytes()).hexdigest()
        reg["adapters"][size]["adapter_model_safetensors_sha256"] = st_sha
        reg["adapters"][size]["adapter_config_json_sha256"] = cfg_sha
    reg_out = tmp_path / "registry_local.json"
    reg_out.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return root, reg_out


def _install_fake_demo_stack(monkeypatch, *, cuda_available: bool = True, raise_oom: bool = False):
    captured: dict[str, object] = {"add_special_tokens_args": [], "active_adapter_calls": []}

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)

    class FakeTok:
        def __init__(self):
            self.pad_token = "<|endoftext|>"
            self.eos_token = "<|im_end|>"
            self.pad_token_id = 151643
            self.eos_token_id = 151645
            self.bos_token_id = 151643
            self.padding_side = "right"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            return f"<|sys|>{messages[0]['content']}<|user|>{messages[1]['content']}<|assistant|>"

        def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=True):
            assert self.padding_side == "left"
            assert add_special_tokens is False
            captured["add_special_tokens_args"].append(add_special_tokens)
            self._last_prompts = list(prompts)
            seqs = [[1_000_000 + i for i in range(len(p))] for p in prompts]
            max_w = max(len(s) for s in seqs)
            ids = [[self.pad_token_id] * (max_w - len(s)) + s for s in seqs]
            mask = [[0] * (max_w - len(s)) + [1] * len(s) for s in seqs]
            return _FakeBatch(
                {"input_ids": _FakeTensorList(ids), "attention_mask": _FakeTensorList(mask)}
            )

        def decode(self, tokens, skip_special_tokens=True):
            return "".join(
                chr(t) for t in tokens if 32 <= t < 1_000_000 and t not in (151643, 151645)
            )

    tok = FakeTok()

    class FakeBase:
        def __init__(self):
            self.device = "cuda:0" if cuda_available else "cpu"
            self.config = types.SimpleNamespace(_commit_hash=demo.EXPECTED_BASE_MODEL_REVISION)
            self.generation_config = types.SimpleNamespace(
                bos_token_id=151643,
                pad_token_id=151643,
                eos_token_id=[151645, 151643],
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            )
            self.active_adapter = "untuned"

        def eval(self):
            return self

        def generate(self, input_ids=None, attention_mask=None, **kwargs):
            assert kwargs["eos_token_id"] == [151645, 151643]
            assert kwargs["max_new_tokens"] == 256
            assert kwargs["do_sample"] is False
            if raise_oom:
                raise RuntimeError("CUDA out of memory")
            prompt_w = len(input_ids[0])
            captured["active_adapter_calls"].append(self.active_adapter)
            suffix = [ord(c) for c in f"out:{self.active_adapter}"]
            return [[self.generation_config.pad_token_id] * prompt_w + suffix + [151645]]

    base = FakeBase()

    class FakePeft:
        def __init__(self, wrapped_base, adapter_name: str):
            self.base = wrapped_base
            self.device = wrapped_base.device
            self._adapters = {adapter_name}
            self.base.active_adapter = adapter_name
            self._disabled = False

        def load_adapter(self, path, adapter_name):
            self._adapters.add(adapter_name)

        def set_adapter(self, adapter_name):
            assert adapter_name in self._adapters
            self.base.active_adapter = adapter_name

        def disable_adapter(self):
            outer = self

            class _Ctx:
                def __enter__(self_ctx):
                    self_ctx.prev = outer.base.active_adapter
                    outer.base.active_adapter = "untuned"

                def __exit__(self_ctx, *args):
                    outer.base.active_adapter = self_ctx.prev

            return _Ctx()

        def eval(self):
            return self

        def generate(self, **kwargs):
            return self.base.generate(**kwargs)

    tf_mod = types.ModuleType("transformers")
    tf_mod.BitsAndBytesConfig = lambda **kw: kw
    tf_mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: tok)
    tf_mod.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: base)

    peft_mod = types.ModuleType("peft")
    peft_mod.PeftModel = types.SimpleNamespace(
        from_pretrained=lambda b, path, adapter_name="default": FakePeft(b, adapter_name)
    )

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", tf_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    return captured


def test_demo_startup_refuses_mismatched_manifest_or_adapter_hash(tmp_path):
    bad_bm = tmp_path / "bad_bm.json"
    bm = json.loads(BM_PATH.read_text(encoding="utf-8"))
    bm["base_model"]["revision"] = "deadbeef" * 5
    bad_bm.write_text(json.dumps(bm), encoding="utf-8")

    with pytest.raises(demo.BenchmarkProtocolError, match="revision"):
        demo.load_locked_demo_spec(bad_bm, REG_PATH)

    ad_root = tmp_path / "tampered_adapters"
    (ad_root / "5000").mkdir(parents=True)
    (ad_root / "5000" / "adapter_model.safetensors").write_bytes(b"tampered")
    (ad_root / "5000" / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": demo.EXPECTED_BASE_MODEL_ID, "r": 16}),
        encoding="utf-8",
    )
    rc = run_demo_cli.main(
        [
            "--benchmark-manifest",
            str(BM_PATH),
            "--adapter-registry",
            str(REG_PATH),
            "--adapter-5000",
            str(ad_root / "5000"),
            "--verify-only",
        ]
    )
    assert rc == 2


def test_demo_verify_only_discovers_all_adapters(tmp_path, capsys):
    root, reg_path = _make_locked_fake_adapter_root(tmp_path)
    rc = run_demo_cli.main(
        [
            "--benchmark-manifest",
            str(BM_PATH),
            "--adapter-registry",
            str(reg_path),
            "--adapters-root",
            str(root),
            "--verify-only",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "verified"
    assert out["verified_adapters"] == [1000, 3000, 5000]


def test_demo_validate_input_engine_switching_no_logging_and_graceful_errors(
    tmp_path, monkeypatch, capsys, caplog
):
    root, reg_path = _make_locked_fake_adapter_root(tmp_path)
    locked = demo.load_locked_demo_spec(BM_PATH, reg_path)
    adapters = demo.resolve_demo_adapters(demo.discover_adapters_in_root(root), locked_spec=locked)
    captured = _install_fake_demo_stack(monkeypatch, cuda_available=True)

    engine = demo.DemoInferenceEngine(locked_spec=locked, adapters=adapters, max_input_chars=40)
    assert engine.default_key() == "qlora_5000"
    engine.load()

    # Empty string, whitespace, non-string, invalid UTF-8 surrogate, NUL, and oversize inputs fail cleanly
    out, _, meta = engine.normalize("", "qlora_5000")
    assert out == "" and "Lỗi đầu vào" in meta
    out, _, meta = engine.normalize("   ", "qlora_5000")
    assert out == "" and "Lỗi đầu vào" in meta
    out, _, meta = engine.normalize(None, "qlora_5000")  # type: ignore[arg-type]
    assert out == "" and "Lỗi đầu vào" in meta
    out, _, meta = engine.normalize("\ud800", "qlora_5000")
    assert out == "" and "UTF-8" in meta
    out, _, meta = engine.normalize("abc\x00def", "qlora_5000")
    assert out == "" and "NUL" in meta
    out, _, meta = engine.normalize("x" * 41, "qlora_5000")
    assert out == "" and "vượt giới hạn 40" in meta
    out, _, meta = engine.normalize("hop le", "unknown_model_key")
    assert out == "" and "chưa có thư mục adapter cục bộ" in meta

    # Default 5k recommendation + switching to untuned Qwen shares one model & logs zero raw user input
    secret_phrase = "du_lieu_nhay_cam_nguoi_dung_123"
    pred_5k, lat_5k, meta_5k = engine.normalize(
        secret_phrase, demo.MODEL_CHOICE_LABELS["qlora_5000"]
    )
    pred_base, _, _ = engine.normalize(secret_phrase, demo.MODEL_CHOICE_LABELS["untuned_qwen"])
    assert pred_5k == "out:qlora_5000"
    assert pred_base == "out:untuned"
    assert "ms" in lat_5k and "QLoRA 5,000" in meta_5k
    assert captured["add_special_tokens_args"] == [False, False]
    assert captured["active_adapter_calls"] == ["qlora_5000", "untuned"]
    io_out = capsys.readouterr()
    assert secret_phrase not in io_out.out + io_out.err + caplog.text

    # Missing GPU -> friendly error exit=2 cleanly
    _install_fake_demo_stack(monkeypatch, cuda_available=False)
    no_gpu_engine = demo.DemoInferenceEngine(locked_spec=locked, adapters=adapters, precision="nf4")
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        no_gpu_engine.load()

    # OOM during inference -> graceful message without crash
    _install_fake_demo_stack(monkeypatch, cuda_available=True, raise_oom=True)
    oom_engine = demo.DemoInferenceEngine(locked_spec=locked, adapters=adapters)
    oom_engine.load()
    out_oom, _, meta_oom = oom_engine.normalize("mik ko bt", "qlora_5000")
    assert out_oom == "" and "OOM" in meta_oom


def test_demo_strict_no_silent_fallback_concurrency_timeout_and_share_guard(tmp_path, monkeypatch):
    root, reg_path = _make_locked_fake_adapter_root(tmp_path)
    locked = demo.load_locked_demo_spec(BM_PATH, reg_path)
    adapters = demo.resolve_demo_adapters(demo.discover_adapters_in_root(root), locked_spec=locked)
    _install_fake_demo_stack(monkeypatch, cuda_available=True)

    engine = demo.DemoInferenceEngine(
        locked_spec=locked,
        adapters=adapters,
        request_timeout_seconds=0.05,
    )
    engine.load()

    # Refuses silent fallback if adapter mismatch occurs inside model
    monkeypatch.setattr(engine.model, "set_adapter", lambda key: None)
    engine.model.base.active_adapter = "qlora_1000"
    engine.model.active_adapter = "qlora_1000"
    out_fb, _, meta_fb = engine.normalize("mik ko bt", "qlora_5000")
    assert out_fb == "" and "Suy luận không thành công" in meta_fb

    # Refuses untuned mode if disable_adapter missing on wrapped PEFT model
    monkeypatch.delattr(type(engine.model), "disable_adapter")
    out_un, _, meta_un = engine.normalize("mik ko bt", "untuned_qwen")
    assert out_un == "" and "Suy luận không thành công" in meta_un

    # Enforces lock timeout when previous inference holds lock
    assert engine._lock.acquire(blocking=False)
    try:
        out_to, _, meta_to = engine.normalize("mik ko bt", "qlora_5000")
        assert out_to == "" and "Timeout" in meta_to
    finally:
        engine._lock.release()

    # Refuses public --share unless --confirm-public-share is passed
    rc_share = run_demo_cli.main(
        [
            "--benchmark-manifest",
            str(BM_PATH),
            "--adapter-registry",
            str(reg_path),
            "--adapters-root",
            str(root),
            "--share",
        ]
    )
    assert rc_share == 2


def test_gradio_colab_notebook_is_valid_raw_free_and_safe():
    import ast
    import re

    nb_path = REPO_ROOT / "notebooks" / "vietnorm_qlora_t4_gradio_demo.ipynb"
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}", raw)
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    srcs: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") == []
            src = "".join(cell.get("source") or [])
            ast.parse(src)
            srcs.append(src)
    joined = "\n".join(srcs)
    assert "ALLOW_PUBLIC_SHARE = False" in joined
    assert "os.chdir(UPLOAD_STAGE_DIR)" in joined
    assert "--verify-only" in joined
    assert "jedi==0.19.2" in joined


def test_demo_synthetic_examples_only_and_gradio_blocks_builder(tmp_path, monkeypatch):
    root, reg_path = _make_locked_fake_adapter_root(tmp_path)
    locked = demo.load_locked_demo_spec(BM_PATH, reg_path)
    adapters = demo.resolve_demo_adapters(demo.discover_adapters_in_root(root), locked_spec=locked)
    engine = demo.DemoInferenceEngine(locked_spec=locked, adapters=adapters)

    assert len(demo.SYNTHETIC_EXAMPLES) >= 2
    assert all(len(pair) == 2 for pair in demo.SYNTHETIC_EXAMPLES)
    assert "statistical" not in demo.ACCEPTED_BENCHMARK_MARKDOWN.lower()
    assert "không lưu" in demo.RESEARCH_DISCLAIMER.lower()
    assert "rà soát riêng" in demo.RESEARCH_DISCLAIMER.lower()

    # Empty adapter set defaults safely to untuned Qwen without loading adapters
    untuned_only_engine = demo.DemoInferenceEngine(locked_spec=locked, adapters={})
    assert untuned_only_engine.default_key() == "untuned_qwen"
    assert untuned_only_engine.available_keys() == ["untuned_qwen"]

    # Fake minimal gradio module to test UI wiring without requiring gradio in CPU CI
    recorded: dict[str, object] = {}

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Widget:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def click(self, **kwargs):
            recorded["click"] = kwargs

    fake_gr = types.ModuleType("gradio")
    fake_gr.Blocks = lambda **kw: recorded.__setitem__("blocks", kw) or _Ctx()
    fake_gr.Row = lambda: _Ctx()
    fake_gr.Markdown = lambda text: recorded.setdefault("markdowns", []).append(text)
    fake_gr.Radio = lambda **kw: recorded.__setitem__("radio", kw) or _Widget(**kw)
    fake_gr.Textbox = lambda **kw: _Widget(**kw)
    fake_gr.Button = lambda text, **kw: _Widget(label=text, **kw)
    fake_gr.Examples = lambda **kw: recorded.__setitem__("examples", kw)

    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    demo.build_gradio_blocks(engine)
    assert recorded["blocks"]["analytics_enabled"] is False
    assert recorded["radio"]["value"] == demo.MODEL_CHOICE_LABELS["qlora_5000"]
    assert recorded["examples"]["cache_examples"] is False
    assert recorded["click"]["api_name"] is False
