# Hướng dẫn chạy Gradio Web Demo (Issue #19)

Ứng dụng demo cho phép thử nghiệm trực tiếp **Qwen2.5-1.5B-Instruct gốc** hoặc các adapter **QLoRA 1k / 3k / 5k** bằng mô hình thật (không hardcode đầu ra), mặc định khuyến nghị **QLoRA 5,000 (`checkpoint-1250`)** dựa trên kết quả Dev tốt nhất (`EM=0.589524`, `ERR=0.685644`).

## 1. Yêu cầu phần cứng & môi trường

- **GPU đề xuất:** Google Colab **NVIDIA Tesla T4** (15.360 MiB VRAM) với môi trường tham chiếu [envs/colab-t4-requirements.txt](../envs/colab-t4-requirements.txt) (~1,5 GB VRAM cho base NF4 + adapter).
- **Cài đặt trên Colab / máy có GPU CUDA:**

```bash
pip install -e ".[train,demo]" --no-deps
pip install -r envs/colab-t4-requirements.txt
pip install "gradio>=4,<6"
```

## 2. Chuẩn bị thư mục adapter cục bộ (không commit lên Git)

Giải nén `selected_adapter` từ các gói `complete_bundle.zip` của Issue #14 vào thư mục ngoài repository (ví dụ `/content/adapters/`):

```text
/content/adapters/
├── 1000/   # adapter_model.safetensors + adapter_config.json
├── 3000/   # adapter_model.safetensors + adapter_config.json
└── 5000/   # adapter_model.safetensors + adapter_config.json
```

Kiểm tra khóa protocol và SHA-256 adapter trên CPU trước khi nạp mô hình GPU:

```bash
python scripts/run_demo.py \
  --adapters-root /content/adapters \
  --verify-only
```

## 3. Khởi chạy Web Demo trên Google Colab T4

Sử dụng notebook [notebooks/vietnorm_qlora_t4_gradio_demo.ipynb](../notebooks/vietnorm_qlora_t4_gradio_demo.ipynb) hoặc chạy CLI:

```bash
# Mặc định chỉ mở nội bộ / Colab inline (không tự tạo public link):
python scripts/run_demo.py \
  --adapters-root /content/demo_adapters \
  --precision nf4 \
  --host 0.0.0.0 \
  --port 7860

# Chỉ bật đường link công khai khi người dùng chủ động xác nhận:
python scripts/run_demo.py \
  --adapters-root /content/demo_adapters \
  --precision nf4 \
  --host 0.0.0.0 \
  --port 7860 \
  --share \
  --confirm-public-share
```

Hoặc truyền trực tiếp từng đường dẫn qua `--adapter-1000`, `--adapter-3000`, `--adapter-5000`. Nếu không truyền adapter nào, demo vẫn có thể chạy ở chế độ đối chứng với **Qwen2.5-1.5B-Instruct (Gốc)** trên GPU.

## 4. Chính sách an toàn, quyền riêng tư và giấy phép

- **Khóa provenance khi khởi động:** Từ chối khởi chạy nếu `benchmark_manifest.json`, `selected_adapters_1k_3k_5k.json`, model revision (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), hoặc SHA-256 adapter không khớp.
- **Không log đầu vào mặc định:** Tắt Gradio analytics (`analytics_enabled=False`, `show_api=False`) và không ghi văn bản người dùng nhập vào file hoặc console.
- **Giới hạn & giấy phép:** Mã nguồn thuộc `MIT`; mô hình nền `Qwen/Qwen2.5-1.5B-Instruct` thuộc `Apache-2.0`; dữ liệu huấn luyện `ngxtnhi/ViLexNorm` thuộc `CC BY-NC-SA 4.0`. Quyền phân phối trọng số adapter không mặc nhiên suy ra từ giấy phép dữ liệu mà cần rà soát riêng trước khi phát hành công khai; theo chính sách thận trọng hiện tại của dự án, chỉ phục vụ nghiên cứu học thuật phi thương mại và không đưa file `.safetensors` lên Git. Kết quả trên demo không thay thế số liệu benchmark.
