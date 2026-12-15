# Dự thảo Release Notes — `v0.1.0` (Chờ Maintainer Phê duyệt)

> **Trạng thái:** Bản nháp chuẩn bị cho Issue #18. **Chưa gắn Git tag và chưa phát hành GitHub Release công khai khi chưa có phê duyệt của maintainer.**

## 1. Tổng quan phát hành mã nguồn (`MIT`)

Bản `v0.1.0` đóng gói bộ công cụ nghiên cứu **VietNorm-QLoRA** hoàn chỉnh để tái lập bài toán tinh chỉnh `Qwen/Qwen2.5-1.5B-Instruct` bằng QLoRA 4-bit NF4 chuẩn hóa văn bản tiếng Việt trên mạng xã hội:

- **Chuẩn bị dữ liệu & Chống rò rỉ dữ liệu (`prepare_data.py`, `audit.py`, `training_gate.py`):** Tải và xác minh SHA-256 ba split chính thức `ngxtnhi/ViLexNorm` (`1070c6b9b00830fad278f48d9797df9ae1c942ac`), lọc tất định chính sách `l4-v1` (còn `8.351` mẫu train sạch, `dev=1.050`, `test=1.045`), sinh nested subsets `1.000 ⊂ 3.000 ⊂ 5.000` (UTF-8 LF) và khóa gate trước khi import GPU.
- **Hệ thống Metric & Protocol (`err_metrics.py`, `semantic_preservation.py`, `benchmark_protocol.py`):** Cài đặt `ERR v2` nội bộ (không gắn nhãn paper-compatible), `correction_event` Precision/Recall với giới hạn DP an toàn, kiểm tra bảo toàn heuristic `v1.1` và đóng băng manifest bất biến tại [benchmarks/v1-l4/benchmark_manifest.json](../benchmarks/v1-l4/benchmark_manifest.json) (`SHA-256: 9FA52B94...`).
- **Huấn luyện & Đánh giá QLoRA (`train_qlora.py`, `dtype_guard.py`, `run_manifest.py`, `run_baseline.py`, `adapter_evaluator.py`, `inference.py`):** Khắc phục xung đột BF16 `GradScaler` của TRL `0.29.1` trên T4 bằng ép kiểu trainable FP32, tách phạm vi đo VRAM/wall-time/trainable params, hỗ trợ resume kiểm chứng hash và tái tính CPU `recompute-from-predictions`.
- **Notebook tái lập & Tài liệu:** [notebooks/vietnorm_qlora_reproducible_t4.ipynb](../notebooks/vietnorm_qlora_reproducible_t4.ipynb), [MODEL_CARD.md](../MODEL_CARD.md), [docs/results_summary.md](results_summary.md) và [docs/dependency_inventory.md](dependency_inventory.md).

## 2. Kết quả Benchmark Đã Xác minh (Colab Tesla T4, Held-out Test `N = 1.045`)

| Hệ thống | Exact Match ↑ | CER ↓ | ERR (v2) ↑ | Tham số cập nhật |
|---|---:|---:|---:|---:|
| Identity Baseline | `0.000000` (`0`) | `0.099024` | `0.000000` | — |
| Untuned Qwen2.5-1.5B (`#12`) | `0.025837` (`27`) | `0.347757` | `-1.413894` | `0` |
| QLoRA 1,000 (`ckpt-250`) | `0.407656` (`426`) | `0.058118` | `0.485441` | `1.1820%` (FP32) |
| QLoRA 3,000 (`ckpt-750`) | `0.543541` (`568`) | `0.037551` | `0.641847` | `1.1820%` (FP32) |
| **QLoRA 5,000 (`ckpt-1250`)** | **`0.589474` (`616`)** | **`0.033049`** | **`0.688020`** | **`1.1820%` (FP32)** |

## 3. Phạm vi đóng gói & Lưu ý pháp lý

- **Không bao gồm trong bản phát hành mã nguồn:** Không đính kèm dữ liệu thô `ViLexNorm`, file `.safetensors`, checkpoint, raw predictions JSONL hay tài liệu Word riêng tư.
- **Giấy phép:** Mã nguồn thuộc **MIT**; base model thuộc **Apache-2.0**; dữ liệu thuộc **CC BY-NC-SA 4.0**. Không mặc định coi giấy phép dữ liệu tự động chi phối hay cho phép phát hành rộng rãi trọng số LoRA khi chưa có đánh giá pháp lý riêng.
- **Giới hạn:** Thực nghiệm chạy trên 1 hạt giống (`seed=42`) với số optimizer steps tỷ lệ kích thước train (`250/750/1250`), giữ 2 cảnh báo near-duplicate `dev-test` (`l4-v1`), `ERR v2` là quy ước nội bộ, chưa kiểm định ý nghĩa thống kê đa seed.
