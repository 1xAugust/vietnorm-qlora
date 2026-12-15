# Dependency Inventory — VietNorm-QLoRA (`v0.1.0`)

## 1. Môi trường phát triển & CI (CPU-only)

- **Python hỗ trợ:** `>=3.10` (CI kiểm thử trên `3.10` và `3.14`).
- **Core runtime (`dependencies` trong `pyproject.toml`):** chỉ sử dụng Python Standard Library (`[]`) cho `prepare_data`, `audit_data`, `err_metrics`, `semantic_preservation`, `benchmark_protocol`, `training_gate` và `cli`.
- **Dev/CI (`[project.optional-dependencies].dev`):**
  - `pytest>=8`
  - `ruff>=0.14,<1`

## 2. Môi trường GPU tham chiếu (Google Colab NVIDIA Tesla T4 — Đã xác minh trên `Runtime 2026.01`)

Xem tệp khai báo [envs/colab-t4-requirements.txt](../envs/colab-t4-requirements.txt) và [envs/colab-t4.json](../envs/colab-t4.json):

| Gói | Phiên bản khóa / xác minh trên Colab T4 | Vai trò |
|---|---|---|
| Python | `3.12.12` (khóa `[3.10, 3.13)` cho GPU) | Runtime Colab `2026.01` |
| `torch` | `2.9.0+cu126` (giữ nguyên bản Colab nếu thuộc `[2.5.0, 2.10.0)`) | Tính toán GPU CUDA 12.6 |
| `transformers` | `4.57.6` | Load Qwen2.5-1.5B-Instruct & tokenizer |
| `trl` | `0.29.1` | `SFTTrainer` / `SFTConfig` (kèm `dtype_guard` FP32 trên T4) |
| `peft` | `0.18.1` | LoRA `r=16, alpha=32` & `get_nb_trainable_parameters()` |
| `accelerate` | `1.10.1` | Phân phối thiết bị & `GradScaler` FP16 |
| `bitsandbytes` | `0.49.2` | Lượng tử hóa 4-bit NF4 double-quant |
| `datasets` | `4.8.5` | Nạp JSONL SFT cục bộ |
| `sentencepiece` | `0.2.1` | Tokenizer fallback dependency |
| `jedi` | `0.19.2` (bổ sung trên Colab cho IPython `7.34.0`) | Khắc phục phụ thuộc Colab `pip check` |

## 3. Tùy chọn Demo (`[project.optional-dependencies].demo` — PR #44)

- `gradio>=4,<6` (chỉ cài khi chạy Web Demo; không cài mặc định trong CPU CI).
