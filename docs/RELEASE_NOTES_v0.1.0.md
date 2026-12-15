# Release Notes — `VietNorm-QLoRA v0.1.0`

> **Trạng thái:** Phát hành mã nguồn chính thức theo phê duyệt của maintainer ngày `2026-12-15` (giấy phép **MIT**). Bản phát hành **chỉ gồm mã nguồn, notebook, hướng dẫn sử dụng, tài liệu kỹ thuật và kết quả thực nghiệm tổng hợp**; không đính kèm trọng số adapter, checkpoint, dữ liệu ViLexNorm thô, raw predictions, báo cáo Word hoặc thông tin cá nhân.

## 1. Tổng quan phát hành mã nguồn (`MIT`)

Bản `v0.1.0` đóng gói bộ công cụ nghiên cứu **VietNorm-QLoRA** để tái lập pipeline tinh chỉnh `Qwen/Qwen2.5-1.5B-Instruct` bằng QLoRA 4-bit NF4 cho bài toán chuẩn hóa văn bản tiếng Việt trên mạng xã hội:

- **Chuẩn bị dữ liệu & Chống rò rỉ dữ liệu (`prepare_data.py`, `audit.py`, `training_gate.py`):** Tải và xác minh SHA-256 ba split chính thức `ngxtnhi/ViLexNorm` (`1070c6b9b00830fad278f48d9797df9ae1c942ac`), lọc tất định chính sách `l4-v1` (còn `8.351` mẫu train sạch, `dev=1.050`, `test=1.045`), sinh nested subsets `1.000 ⊂ 3.000 ⊂ 5.000` (UTF-8 LF) và khóa gate trước khi import GPU.
- **Hệ thống Metric & Protocol (`err_metrics.py`, `semantic_preservation.py`, `benchmark_protocol.py`):** Cài đặt `ERR v2` nội bộ (không gắn nhãn paper-compatible), `correction_event` Precision/Recall với giới hạn DP an toàn, kiểm tra bảo toàn heuristic `v1.1` và đóng băng manifest bất biến tại [benchmarks/v1-l4/benchmark_manifest.json](../benchmarks/v1-l4/benchmark_manifest.json) (`SHA-256: 9FA52B94...`).
- **Huấn luyện, Đánh giá & Demo (`train_qlora.py`, `dtype_guard.py`, `run_manifest.py`, `run_baseline.py`, `adapter_evaluator.py`, `inference.py`, `demo.py`, `run_demo.py`):** Khắc phục xung đột BF16 `GradScaler` của TRL `0.29.1` trên T4 bằng ép kiểu trainable FP32, tách phạm vi đo VRAM/wall-time/trainable params, hỗ trợ resume kiểm chứng hash, tái tính CPU `recompute-from-predictions` và ứng dụng Gradio đối chứng an toàn (không log raw input mặc định).
- **Notebook & Tài liệu:** [notebooks/vietnorm_qlora_reproducible_t4.ipynb](../notebooks/vietnorm_qlora_reproducible_t4.ipynb), [notebooks/vietnorm_qlora_t4_gradio_demo.ipynb](../notebooks/vietnorm_qlora_t4_gradio_demo.ipynb), [MODEL_CARD.md](../MODEL_CARD.md), [DATA.md](../DATA.md), [CITATION.cff](../CITATION.cff), [docs/results_summary.md](results_summary.md), [docs/gradio_demo.md](gradio_demo.md) và [docs/dependency_inventory.md](dependency_inventory.md).

## 2. Kết quả Benchmark Tổng hợp Đã Xác minh (Colab Tesla T4, Held-out Test `N = 1.045`)

| Hệ thống | Exact Match ↑ | CER ↓ | ERR (v2) ↑ | Tham số cập nhật |
|---|---:|---:|---:|---:|
| Identity Baseline | `0.000000` (`0`) | `0.099024` | `0.000000` | — |
| Untuned Qwen2.5-1.5B | `0.025837` (`27`) | `0.347757` | `-1.413894` | `0` |
| QLoRA 1,000 (`ckpt-250`) | `0.407656` (`426`) | `0.058118` | `0.485441` | `1.1820%` (FP32) |
| QLoRA 3,000 (`ckpt-750`) | `0.543541` (`568`) | `0.037551` | `0.641847` | `1.1820%` (FP32) |
| **QLoRA 5,000 (`ckpt-1250`)** | **`0.589474` (`616`)** | **`0.033049`** | **`0.688020`** | **`1.1820%` (FP32)** |

- Kiểm thử demo trực tiếp trên Tesla T4 với đủ 4 mô hình (`Qwen gốc`, `QLoRA 1k/3k/5k`) hoạt động đúng hợp đồng inference (`1.199,7 ms` trên 5k ở 1 ca đo; vẫn còn lỗi chuẩn hóa chưa hoàn chỉnh / hiểu sai từ viết tắt như đã ghi nhận trung thực trong `MODEL_CARD.md`).

## 3. Phạm vi đóng gói, Quyết định Trọng số & Giới hạn Kiểm thử

- **Không bao gồm trong bản phát hành `v0.1.0`:** Không phát hành trọng số adapter (`.safetensors`), checkpoint, dữ liệu `ViLexNorm` thô, raw predictions JSONL, báo cáo Word hay thông tin cá nhân.
- **Quyết định về trọng số adapter & giấy phép:** Mã nguồn thuộc **MIT** (`VietNorm-QLoRA Contributors` trong `CITATION.cff`); base model `Qwen/Qwen2.5-1.5B-Instruct` thuộc **Apache-2.0**; dữ liệu huấn luyện thuộc **CC BY-NC-SA 4.0**. Dự án ghi nhận quyết định **chưa phân phối công khai trọng số adapter** do cần rà soát riêng quyền sử dụng và phân phối.
- **Giới hạn kiểm thử & tái lập còn tồn tại:**
  - Notebook tái lập `vietnorm_qlora_reproducible_t4.ipynb` đã chạy kiểm chứng từ runtime Colab T4 sạch tới `--preflight` (`status=READY`, `5000/1050/1045`), còn bản vá 2 dòng Cell 5 (sửa khóa kiểm tra schema và tên file preflight khi chạy lại) được xác minh bằng regression tests trên CPU — **không tuyên bố đã tái lập lại toàn bộ quá trình huấn luyện** từ notebook này.
  - Thực nghiệm chạy trên 1 hạt giống (`seed=42`) với số optimizer steps tỷ lệ kích thước train (`250/750/1250`), giữ `2` cảnh báo near-duplicate `dev-test` (`l4-v1`), `ERR v2` là quy ước nội bộ (không phải paper-compatible), bảo toàn ngữ nghĩa là heuristic và chưa kiểm định ý nghĩa thống kê đa seed.
