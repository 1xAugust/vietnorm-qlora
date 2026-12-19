"""Safe Gradio web demo backend and UI builder for verified VietNorm-QLoRA adapters (Issue #19)."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .adapter_evaluator import SUPPORTED_SUBSET_SIZES, verify_adapter_provenance
from .benchmark_protocol import (
    BenchmarkProtocolError,
    _load_and_verify_frozen_manifest,
    _sha256_canonical,
)
from .inference import (
    SUPPORTED_PRECISIONS,
    build_quant_config,
    generate_normalization_batch,
    prepare_tokenizer_for_inference,
    resolve_generation_contract,
)
from .run_manifest import resolve_hf_revision, sanitize_error

DEFAULT_MAX_INPUT_CHARS = 512
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
EXPECTED_BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
EXPECTED_BASE_MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

MODEL_CHOICE_LABELS: dict[str, str] = {
    "qlora_5000": "QLoRA 5,000 (Khuyến nghị - tốt nhất trên Dev)",
    "qlora_3000": "QLoRA 3,000",
    "qlora_1000": "QLoRA 1,000",
    "untuned_qwen": "Qwen2.5-1.5B-Instruct (Gốc - chưa tinh chỉnh)",
}
MODEL_CHOICE_ORDER: tuple[str, ...] = ("qlora_5000", "qlora_3000", "qlora_1000", "untuned_qwen")

# Strictly synthetic illustrative inputs (never ViLexNorm corpus rows).
SYNTHETIC_EXAMPLES: list[list[str]] = [
    ["mik ko bt bn oi", MODEL_CHOICE_LABELS["qlora_5000"]],
    ["Giá vé ngày 15/12 là 120.000đ tại Hà Nội.", MODEL_CHOICE_LABELS["qlora_5000"]],
    ["ê m ơi mai đi ún trà sữa hem :))", MODEL_CHOICE_LABELS["qlora_5000"]],
]

RESEARCH_DISCLAIMER = (
    "**Lưu ý nghiên cứu & quyền riêng tư:** Demo chỉ phục vụ nghiên cứu học thuật phi thương mại "
    "(mã nguồn MIT; mô hình nền Apache-2.0; dữ liệu ViLexNorm CC BY-NC-SA 4.0; "
    "quyền phân phối adapter được rà soát riêng; chỉ dùng học thuật phi thương mại). "
    "Kết quả suy luận có thể sai sót, không dùng cho mục đích thương mại hoặc quyết định rủi ro cao. "
    "Ứng dụng **không lưu hoặc ghi log văn bản đầu vào mặc định** và kết quả demo không phải số đo benchmark."
)

ACCEPTED_BENCHMARK_MARKDOWN = """### Kết quả Benchmark Đã Nghiệm Thu (Colab T4, Protocol `v1-l4`, Test `N = 1,045`)

| Hệ thống | Dev EM (`N=1,050`) | Test EM (`N=1,045`) ↑ | Test CER ↓ | Test ERR (v2) ↑ | Tham số cập nhật |
|---|---:|---:|---:|---:|---:|
| Identity Baseline (`#11`) | — | `0.000000` | `0.099024` | `0.000000` | — |
| Untuned Qwen2.5-1.5B (`#12`) | `0.022857` | `0.025837` | `0.347757` | `-1.413894` | `0` |
| QLoRA 1,000 (`ckpt-250`) | `0.440000` | `0.407656` | `0.058118` | `0.485441` | `1.1820%` (FP32) |
| QLoRA 3,000 (`ckpt-750`) | `0.542857` | `0.543541` | `0.037551` | `0.641847` | `1.1820%` (FP32) |
| **QLoRA 5,000 (`ckpt-1250`)** | **`0.589524`** | **`0.589474`** | **`0.033049`** | **`0.688020`** | **`1.1820%` (FP32)** |

> *Giới hạn:* Chạy trên 1 hạt giống (`seed=42`) với số steps tỷ lệ theo tập train (`250/750/1250`), chưa kiểm định ý nghĩa thống kê; `ERR v2` theo quy ước nội bộ (`paper_compatible=false`); `l4-v1` giữ 2 cảnh báo near-duplicate `dev-test`.
"""


def validate_user_text(text: Any, *, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> str:
    """Validate single-input UTF-8 text without logging raw content."""
    if not isinstance(text, str):
        raise ValueError("Đầu vào phải là chuỗi văn bản hợp lệ.")
    if "\x00" in text:
        raise ValueError("Đầu vào chứa ký tự NUL không hợp lệ.")
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("Đầu vào không phải chuỗi UTF-8 hợp lệ.") from exc
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Vui lòng nhập văn bản tiếng Việt cần chuẩn hóa (không được để trống).")
    if len(cleaned) > max_chars:
        raise ValueError(f"Đầu vào vượt giới hạn {max_chars} ký tự (hiện có {len(cleaned)} ký tự).")
    return cleaned


def load_locked_demo_spec(
    benchmark_manifest_path: Path,
    registry_path: Path,
) -> dict[str, Any]:
    """Verify frozen benchmark manifest and selected-adapters registry before GPU imports."""
    benchmark_manifest = _load_and_verify_frozen_manifest(benchmark_manifest_path)
    base_model = benchmark_manifest.get("base_model") or {}
    if (
        base_model.get("identifier") != EXPECTED_BASE_MODEL_ID
        or base_model.get("revision") != EXPECTED_BASE_MODEL_REVISION
    ):
        raise BenchmarkProtocolError(
            "Locked benchmark_manifest.json base_model/revision mismatches expected Issue #14/#15 model."
        )
    if not registry_path.is_file():
        raise FileNotFoundError(f"Adapter registry not found: {registry_path}")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    bm_sha = _sha256_canonical(benchmark_manifest).upper()
    if str(registry.get("benchmark_manifest_sha256", "")).upper() != bm_sha:
        raise BenchmarkProtocolError(
            "Adapter registry benchmark_manifest_sha256 mismatches locked benchmark_manifest.json."
        )
    reg_base = registry.get("base_model") or {}
    if reg_base.get("identifier") != base_model.get("identifier") or reg_base.get(
        "revision"
    ) != base_model.get("revision"):
        raise BenchmarkProtocolError(
            "Adapter registry base_model/revision mismatches benchmark_manifest.json."
        )
    return {
        "benchmark_manifest": benchmark_manifest,
        "benchmark_manifest_sha256": bm_sha,
        "registry": registry,
        "registry_path": registry_path,
        "base_model": base_model,
        "generation_params": benchmark_manifest["generation_params"],
    }


def resolve_demo_adapters(
    adapter_dirs: Mapping[int, Path | None],
    *,
    locked_spec: Mapping[str, Any],
    verify_registry_hashes: bool = True,
) -> dict[int, dict[str, Any]]:
    """Resolve and verify local adapter directories against the Issue #14 registry."""
    resolved: dict[int, dict[str, Any]] = {}
    benchmark_manifest = locked_spec["benchmark_manifest"]
    registry_path = locked_spec["registry_path"] if verify_registry_hashes else None
    for size in SUPPORTED_SUBSET_SIZES:
        ad_dir = adapter_dirs.get(size)
        if ad_dir is None:
            continue
        prov = verify_adapter_provenance(
            Path(ad_dir),
            subset_size=size,
            benchmark_manifest=benchmark_manifest,
            registry_path=registry_path,
        )
        resolved[size] = {"path": Path(ad_dir), **prov}
    return resolved


def discover_adapters_in_root(adapters_root: Path | None) -> dict[int, Path | None]:
    """Auto-discover local 1000/3000/5000 adapter folders under an optional root directory."""
    found: dict[int, Path | None] = {size: None for size in SUPPORTED_SUBSET_SIZES}
    if adapters_root is None:
        return found
    for size in SUPPORTED_SUBSET_SIZES:
        candidates = (
            adapters_root / str(size),
            adapters_root / f"qlora_{size}",
            adapters_root / f"qlora-{size}",
        )
        for cand in candidates:
            if (cand / "adapter_model.safetensors").is_file() and (
                cand / "adapter_config.json"
            ).is_file():
                found[size] = cand
                break
    return found


class DemoInferenceEngine:
    """Single-base-model inference backend shared across untuned Qwen and QLoRA 1k/3k/5k."""

    def __init__(
        self,
        *,
        locked_spec: Mapping[str, Any],
        adapters: Mapping[int, Mapping[str, Any]],
        precision: str = "nf4",
        max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"Unsupported precision {precision!r}; choose from {SUPPORTED_PRECISIONS}."
            )
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be > 0.")
        self.locked_spec = locked_spec
        self.adapters = {int(k): dict(v) for k, v in adapters.items()}
        self.precision = precision
        self.max_input_chars = max_input_chars
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.model: Any = None
        self.base_model: Any = None
        self.tokenizer: Any = None
        self.torch_mod: Any = None
        self.device: Any = "cpu"
        self.gen_kwargs: dict[str, Any] = {}
        self.resolved_revision: str | None = None
        self.is_peft_wrapped = False
        self.loaded_adapter_keys: set[str] = set()
        self._lock = threading.Lock()

    def available_keys(self) -> list[str]:
        keys: list[str] = []
        for size in (5000, 3000, 1000):
            if size in self.adapters:
                keys.append(f"qlora_{size}")
        keys.append("untuned_qwen")
        return keys

    def default_key(self) -> str:
        if 5000 in self.adapters:
            return "qlora_5000"
        available = self.available_keys()
        return available[0]

    def load(self) -> None:
        """Load locked Qwen base model once and attach any verified local LoRA adapters."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        transformers_mod = sys.modules["transformers"]
        if not torch.cuda.is_available() and self.precision == "nf4":
            raise RuntimeError(
                "Không phát hiện CUDA GPU cho chế độ NF4 4-bit. Vui lòng chạy trên Colab T4 hoặc máy có GPU."
            )

        base_id = self.locked_spec["base_model"]["identifier"]
        base_rev = self.locked_spec["base_model"]["revision"]
        gen_params = self.locked_spec["generation_params"]

        quant_cfg, _ = build_quant_config(self.precision, transformers_mod, torch)
        model_kwargs: dict[str, Any] = {"revision": base_rev}
        if quant_cfg is not None:
            model_kwargs["quantization_config"] = quant_cfg
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float16
            if torch.cuda.is_available():
                model_kwargs["device_map"] = "auto"

        tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_rev)
        prepare_tokenizer_for_inference(tokenizer)
        base_model = AutoModelForCausalLM.from_pretrained(base_id, **model_kwargs)
        base_model.eval()

        resolved_rev = resolve_hf_revision(base_model, base_rev)
        if resolved_rev != base_rev:
            raise BenchmarkProtocolError(
                f"Loaded base model revision {resolved_rev!r} mismatches locked {base_rev!r}."
            )

        active_model: Any = base_model
        self.is_peft_wrapped = False
        self.loaded_adapter_keys = set()
        if self.adapters:
            from peft import PeftModel

            ordered_sizes = [s for s in (5000, 3000, 1000) if s in self.adapters]
            first_size = ordered_sizes[0]
            first_key = f"qlora_{first_size}"
            first_path = str(self.adapters[first_size]["path"])
            active_model = PeftModel.from_pretrained(base_model, first_path, adapter_name=first_key)
            self.loaded_adapter_keys.add(first_key)
            for size in ordered_sizes[1:]:
                key = f"qlora_{size}"
                if not hasattr(active_model, "load_adapter"):
                    raise RuntimeError(
                        "PEFT model không hỗ trợ load nhiều adapter; từ chối fallback âm thầm."
                    )
                active_model.load_adapter(
                    str(self.adapters[size]["path"]),
                    adapter_name=key,
                )
                self.loaded_adapter_keys.add(key)
            active_model.eval()
            self.is_peft_wrapped = True

        _, gen_kwargs, _ = resolve_generation_contract(gen_params, tokenizer, model=base_model)
        self.torch_mod = torch
        self.tokenizer = tokenizer
        self.base_model = base_model
        self.model = active_model
        self.device = getattr(active_model, "device", getattr(base_model, "device", "cpu"))
        self.gen_kwargs = gen_kwargs
        self.resolved_revision = resolved_rev or base_rev

    def _activate_adapter_strict(self, key: str) -> None:
        if key not in self.loaded_adapter_keys:
            raise RuntimeError(f"Adapter `{key}` chưa được nạp; từ chối fallback.")
        if hasattr(self.model, "set_adapter"):
            self.model.set_adapter(key)
        elif len(self.loaded_adapter_keys) > 1:
            raise RuntimeError("PEFT model thiếu set_adapter() khi có nhiều adapter.")
        active_single = getattr(self.model, "active_adapter", None)
        if active_single is not None and active_single != key:
            raise RuntimeError(
                f"Active adapter mismatch ({active_single!r} != {key!r}); từ chối fallback."
            )

    def normalize(self, text: str, choice_label_or_key: str) -> tuple[str, str, str]:
        """Run normalization for one input text and return (output, latency_str, meta_str)."""
        try:
            cleaned = validate_user_text(text, max_chars=self.max_input_chars)
        except ValueError as exc:
            return "", "—", f"Lỗi đầu vào: {exc}"

        if self.model is None or self.tokenizer is None:
            return (
                "",
                "—",
                "Mô hình chưa được tải. Hãy chạy startup/load trên môi trường GPU hợp lệ.",
            )

        key = _resolve_choice_key(choice_label_or_key)
        if key not in self.available_keys():
            return (
                "",
                "—",
                f"Cấu hình `{key}` chưa có thư mục adapter cục bộ. Hãy chọn mô hình đã nạp hoặc bổ sung đường dẫn adapter.",
            )

        acquired = self._lock.acquire(timeout=self.request_timeout_seconds)
        if not acquired:
            return (
                "",
                "—",
                f"Timeout chờ hàng đợi suy luận (> {self.request_timeout_seconds:.0f}s). Vui lòng thử lại sau.",
            )

        t0 = time.perf_counter()
        try:
            if key == "untuned_qwen":
                if self.is_peft_wrapped:
                    if not hasattr(self.model, "disable_adapter"):
                        raise RuntimeError(
                            "PEFT model không hỗ trợ disable_adapter(); từ chối chạy Qwen gốc sai trạng thái."
                        )
                    ctx = self.model.disable_adapter()
                    target_model = self.model
                else:
                    ctx = nullcontext()
                    target_model = self.base_model
                with ctx:
                    preds = generate_normalization_batch(
                        target_model,
                        self.tokenizer,
                        [cleaned],
                        self.gen_kwargs,
                        self.torch_mod,
                        self.device,
                    )
                sha_note = "untuned (no LoRA adapter)"
            else:
                size = int(key.split("_", 1)[1])
                self._activate_adapter_strict(key)
                preds = generate_normalization_batch(
                    self.model,
                    self.tokenizer,
                    [cleaned],
                    self.gen_kwargs,
                    self.torch_mod,
                    self.device,
                )
                ad_sha = str(self.adapters[size].get("adapter_model_safetensors_sha256", ""))
                sha_note = f"adapter SHA-256 `{ad_sha[:12]}...`"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rev_short = (self.resolved_revision or EXPECTED_BASE_MODEL_REVISION)[:12]
            meta = (
                f"Mô hình: {MODEL_CHOICE_LABELS[key]} | Base: {EXPECTED_BASE_MODEL_ID} "
                f"({rev_short}) | {sha_note}"
            )
            return preds[0], f"{elapsed_ms:.1f} ms ({elapsed_ms / 1000.0:.2f} s)", meta
        except Exception as exc:
            err = sanitize_error(exc, stage="demo_inference")
            err_type = str(err.get("error_type", type(exc).__name__))
            raw_lower = str(exc).lower()
            if "out of memory" in raw_lower or err_type == "OutOfMemoryError":
                return (
                    "",
                    "—",
                    f"Lỗi thực thi ({err_type}): GPU hết bộ nhớ (OOM) khi suy luận. Hãy rút ngắn câu đầu vào hoặc khởi động lại runtime.",
                )
            if isinstance(exc, TimeoutError) or "timeout" in raw_lower:
                return (
                    "",
                    "—",
                    f"Lỗi timeout ({err_type}): Quá thời gian suy luận cho phép ({self.request_timeout_seconds:.0f}s).",
                )
            return (
                "",
                "—",
                f"Lỗi thực thi ({err_type}): Suy luận không thành công trên thiết bị hiện tại.",
            )
        finally:
            self._lock.release()


def _resolve_choice_key(choice_label_or_key: str) -> str:
    if choice_label_or_key in MODEL_CHOICE_LABELS:
        return choice_label_or_key
    for k, label in MODEL_CHOICE_LABELS.items():
        if choice_label_or_key == label:
            return k
    return choice_label_or_key


def build_gradio_blocks(engine: DemoInferenceEngine) -> Any:
    """Construct the minimal Gradio Blocks UI without logging inputs by default."""
    import gradio as gr

    choice_labels = [MODEL_CHOICE_LABELS[k] for k in engine.available_keys()]
    default_label = MODEL_CHOICE_LABELS[engine.default_key()]

    with gr.Blocks(
        title="VietNorm-QLoRA — Chuẩn hóa văn bản tiếng Việt trên mạng xã hội",
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# VietNorm-QLoRA — Demo Chuẩn Hóa Văn Bản Tiếng Việt\n"
            + f"Base model khóa: `{EXPECTED_BASE_MODEL_ID}` (revision `{EXPECTED_BASE_MODEL_REVISION[:12]}...`). "
            + "Mặc định khuyến nghị **QLoRA 5,000** dựa trên kết quả tập Dev đã khóa.\n\n"
            + RESEARCH_DISCLAIMER
        )
        with gr.Row():
            model_select = gr.Radio(
                choices=choice_labels,
                value=default_label,
                label="Chọn mô hình (Qwen gốc vs QLoRA 1k/3k/5k)",
            )
        with gr.Row():
            input_box = gr.Textbox(
                label=f"Văn bản tiếng Việt đầu vào (tối đa {engine.max_input_chars} ký tự)",
                placeholder="Ví dụ tổng hợp: mik ko bt bn oi",
                lines=3,
            )
            output_box = gr.Textbox(
                label="Văn bản sau chuẩn hóa",
                lines=3,
                interactive=False,
            )
        with gr.Row():
            run_btn = gr.Button("Chuẩn hóa", variant="primary")
            clear_btn = gr.Button("Xóa nội dung")
        with gr.Row():
            latency_box = gr.Textbox(label="Thời gian suy luận", interactive=False)
            meta_box = gr.Textbox(label="Thông tin mô hình / trạng thái", interactive=False)

        gr.Examples(
            examples=SYNTHETIC_EXAMPLES,
            inputs=[input_box, model_select],
            label="Ví dụ tổng hợp minh họa (không thuộc dữ liệu ViLexNorm)",
            cache_examples=False,
        )
        gr.Markdown(ACCEPTED_BENCHMARK_MARKDOWN)

        run_btn.click(
            fn=engine.normalize,
            inputs=[input_box, model_select],
            outputs=[output_box, latency_box, meta_box],
            api_name=False,
        )
        clear_btn.click(
            fn=lambda: ("", "", "—", "Sẵn sàng"),
            inputs=[],
            outputs=[input_box, output_box, latency_box, meta_box],
            api_name=False,
        )
    if hasattr(demo, "queue"):
        demo.queue(default_concurrency_limit=1)
    return demo
