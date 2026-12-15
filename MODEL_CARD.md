# Model Card: VietNorm-QLoRA (`Qwen2.5-1.5B-Instruct` 1k / 3k / 5k)

## 1. Thông tin chung

- **Nhiệm vụ:** Chuẩn hóa văn bản tiếng Việt trên mạng xã hội (Vietnamese lexical normalization).
- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` tại revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache License 2.0).
- **Phương pháp tinh chỉnh:** QLoRA 4-bit NF4 (`bnb_4bit_use_double_quant=true`, `bnb_4bit_compute_dtype=float16`, `fp16=true`, `bf16=false`), LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `all-linear`, `completion_only_loss=true`, ép trainable parameters sang `torch.float32` sau `SFTTrainer` (`src/vietnorm_qlora/dtype_guard.py`).
- **Số tham số:** `18,464,768` trainable FP32 / `1,562,179,072` tổng logic (`1.1820%`), 392 tensor LoRA FP32.
- **Dữ liệu huấn luyện & đánh giá:** `ngxtnhi/ViLexNorm` tại commit `1070c6b9b00830fad278f48d9797df9ae1c942ac` (CC BY-NC-SA 4.0), chính sách lọc `l4-v1` (còn `8,351` mẫu train sạch; các nested subset `1,000 ⊂ 3,000 ⊂ 5,000` với `seed=42`; giữ nguyên `dev=1,050`, `test=1,045`).
- **Khóa cấu hình & provenance:**
  - Benchmark protocol: [benchmarks/v1-l4/benchmark_manifest.json](benchmarks/v1-l4/benchmark_manifest.json) (`SHA-256: 9FA52B94BCDC40531A6B1561C47D86BA602438557915E31EE7FDF83C8758778F`)
  - Training config: [benchmarks/v1-l4/experiment_14_config.json](benchmarks/v1-l4/experiment_14_config.json)
  - Selected adapters & checksums: [benchmarks/v1-l4/selected_adapters_1k_3k_5k.json](benchmarks/v1-l4/selected_adapters_1k_3k_5k.json)

## 2. Cấu hình được khuyến nghị

Dựa trên kết quả trên tập **Dev (`1,050` mẫu)** khóa trước khi đánh giá Test (`eval_loss` thấp nhất, kế đến `EM`/`ERR`), **QLoRA 5,000 (`checkpoint-1250`)** là adapter mặc định được khuyến nghị trong nghiên cứu và demo (`Dev eval_loss = 0.181027`, `Dev EM = 0.589524`, `Dev ERR = 0.685644`).

| Adapter | Checkpoint | Trainable SHA-256 (`adapter_model.safetensors`) | Dev EM / ERR | Test EM / CER / ERR |
|---|---|---|---:|---:|
| QLoRA 1k | `checkpoint-250` | `ca4fd3a2c53b379c2e26c1c6305767214e4560589d6ebac23eabea846e7fde93` | `0.440000` / `0.412129` | `0.407656` / `0.058118` / `0.485441` |
| QLoRA 3k | `checkpoint-750` | `966de028c80ca35d4e9648811a2e7cbba17f6b090d81c89abda8193425a3c9c8` | `0.542857` / `0.629950` | `0.543541` / `0.037551` / `0.641847` |
| QLoRA 5k | `checkpoint-1250` | `83290eb60e6a35855bb9cf2fbbd5f16c3cd4bb6beb596f4e11196d86517bbc29` | `0.589524` / `0.685644` | `0.589474` / `0.033049` / `0.688020` |

## 3. Giấy phép và phạm vi sử dụng

- **Mục đích hợp lệ:** Nghiên cứu học thuật, tái lập thực nghiệm NLP tiếng Việt, demo phi thương mại có gắn thông báo giới hạn.
- **Ngoài phạm vi (Out-of-Scope):** Không dùng trong hệ thống sản xuất thương mại, y tế, pháp lý hoặc tự động chỉnh sửa văn bản có rủi ro cao mà không có người kiểm duyệt.
- **Quyền phân phối adapter:** Việc giấy phép dữ liệu **CC BY-NC-SA 4.0** (`ngxtnhi/ViLexNorm`) có áp dụng trực tiếp lên trọng số LoRA đã huấn luyện hay không không được mặc định tự động kết luận mà cần rà soát pháp lý riêng trước khi phát hành trọng số công khai. Theo chính sách thận trọng hiện tại của dự án, các adapter không được phát hành dưới giấy phép **MIT** của mã nguồn (cũng như tách biệt với **Apache-2.0** của base model), chỉ dùng cho nghiên cứu học thuật phi thương mại, và các file `.safetensors` không được đưa vào repository Git.

## 4. Hạn chế kỹ thuật và rủi ro

1. **Một seed và số step tỷ lệ kích thước train:** Toàn bộ run dùng `seed=42`, `epochs=2` (`250 / 750 / 1,250` optimizer steps), nên không tuyên bố ý nghĩa thống kê đa seed.
2. **Bảo toàn ngữ nghĩa:** Bộ đếm `semantic_preservation.py` (`v1.1`) là kiểm tra heuristic bề mặt (`semantic_equivalence_proven=false`), không chứng minh tương đương ngữ nghĩa toàn phần. Vẫn ghi nhận các ca lỗi còn lại ở QLoRA 5k trên Test (`263` câu sửa dở dang, `141` over-norm/regressed, `25` chưa sửa, `1/154` lỗi số, `2` chèn tên riêng giả, `31` câu regression khi chuyển từ 3k lên 5k).
3. **ERR nội bộ:** `ERR v2` (`paper_compatible=false`) tuân theo đặc tả dự án ([docs/err_spec.md](docs/err_spec.md)), không so sánh trực tiếp với Bảng 3 của bài báo ViLexNorm.
4. **Cảnh báo dữ liệu gốc & provenance:** Chính sách `l4-v1` giữ `2` cặp near-duplicate tự nhiên giữa `dev` và `test`. Trong đánh giá `#15` trên Colab (`commit f45d403`), cờ `git.dirty` ghi `true` do thao tác upload ZIP vào CWD trước khi chuyển ra `/content/adapter_uploads` (đã khắc phục ở notebook và đối chiếu tái tính CPU `6/6` khớp 100%).
