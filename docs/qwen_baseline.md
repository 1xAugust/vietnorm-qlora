# Untuned Qwen2.5-1.5B-Instruct Baseline (Issue #12)

Tài liệu này mô tả runner `scripts/run_baseline.py` (`src/vietnorm_qlora/baseline_runner.py`) để đối chứng công bằng trước khi fine-tune bằng QLoRA (`#14`).

## 1. Thiết lập bắt buộc để đối chứng công bằng

- **Model & Revision:** đọc trực tiếp từ `benchmark_manifest.json` (`Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), **không gắn LoRA adapter**.
- **Prompt & Generation:** sử dụng nguyên vẹn `SYSTEM_INSTRUCTION` (`prompt.py`) qua `apply_chat_template` và `generation_params` cố định từ protocol `v1-l4` (`do_sample=false`, `num_beams=1`, `max_new_tokens=256`, `repetition_penalty=1.0`).
- **Precision / Quantization (`--precision`):** mặc định `nf4` (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)`), khớp chính xác cấu hình base model của QLoRA để phép so sánh phản ánh đúng đóng góp của LoRA adapter. Tùy chọn `--precision fp16` được ghi tường minh vào `baseline_run_manifest.json` nếu cần thử nghiệm bổ sung.

## 2. Cơ chế resume an toàn và chống ghi đè

- Mỗi mẫu được gắn `id` ổn định `<split>-<index:05d>` và ghi tăng dần từng batch (`flush()`) vào `baseline_predictions.jsonl` (bị `.gitignore` dưới `outputs/`).
- Nếu chạy mới mà không truyền `--resume`, runner từ chối ghi đè nếu đã có artifact.
- Nếu truyền `--resume`:
  - Từ chối nếu `baseline_summary.json` đã hoàn tất (`FileExistsError`).
  - Xác minh `baseline_run_manifest.json` khớp `benchmark_manifest_sha256`, `split`, `split_sha256`, `precision`, `generation_params` và `model_revision`.
  - Kiểm tra mọi dòng đã có trong `baseline_predictions.jsonl` (không trùng ID, không ID ngoài split, khớp `original`/`normalized`) rồi chỉ sinh tiếp các `id` còn thiếu.
- Cuối run gọi `evaluate_against_protocol` (`Issue #11`) để xuất `baseline_summary.json` và ghi thời gian, peak VRAM, GPU, phiên bản gói và checksum vào `baseline_run_manifest.json`.
