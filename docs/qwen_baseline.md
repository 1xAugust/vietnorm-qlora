# Untuned Qwen2.5-1.5B-Instruct Baseline (Issue #12)

Tài liệu này mô tả runner `scripts/run_baseline.py` (`src/vietnorm_qlora/baseline_runner.py`) và hợp đồng suy luận dùng chung (`src/vietnorm_qlora/inference.py`) để đối chứng công bằng trước khi fine-tune bằng QLoRA (`#14`).

## 1. Hợp đồng suy luận dùng chung & thiết lập bắt buộc (`#12` và `#14/#15`)

- **Benchmark manifest cố định:** sử dụng trực tiếp file đã khóa từ Issue `#11` tại `benchmarks/v1-l4/benchmark_manifest.json` (`SHA-256: 9FA52B94BCDC40531A6B1561C47D86BA602438557915E31EE7FDF83C8758778F`), kiểm chứng `dev=1050` và `test=1045`.
- **Model & Revision:** `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, **không gắn LoRA adapter**.
- **Prompt, Chat Template & Tokenization (`inference.py`):**
  - Định dạng qua `apply_chat_template(tokenize=False, add_generation_prompt=True)` dùng `SYSTEM_INSTRUCTION` cố định (`prompt.py`).
  - Tokenize bằng `tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)` với `padding_side = "left"`, kiểm tra `attention_mask` khớp shape `input_ids`, và cắt output theo `seq[prompt_width:]`.
  - Cùng hàm trong `src/vietnorm_qlora/inference.py` sẽ được dùng lại cho các adapter QLoRA `1k/3k/5k` ở `#15`.
- **Generation Config & Multi-EOS:**
  - `generation_config.json` gốc tại revision `989aa79` dùng `eos_token_id = [151645, 151643]` (`<|im_end|>`, `<|endoftext|>`), `pad_token_id = 151643`, `do_sample = true`, `temperature = 0.7`, `top_p = 0.8`, `top_k = 20`.
  - `resolve_generation_contract` **bảo toàn nguyên danh sách `eos_token_id` của model** (không ghi đè thành một token duy nhất), áp dụng cấu hình greedy khóa trong `v1-l4` (`do_sample=false`, `num_beams=1`, `max_new_tokens=256`, `repetition_penalty=1.0`, xóa sạch `temperature=None`, `top_p=None`, `top_k=None`), và ghi lại cả `generation_config_raw` lẫn `generation_config_effective` trong `baseline_run_manifest.json`.
- **Precision / Quantization (`--precision`):** mặc định `nf4` (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)`), khớp chính xác base weights của QLoRA. Không dùng kết quả `test` để chọn `generation_config` hay điều chỉnh cấu hình `#14` (đã khóa trước tại `benchmarks/v1-l4/experiment_14_config.json`).

## 2. Cơ chế resume an toàn & bảo toàn provenance

- Mỗi mẫu được gắn `id` ổn định `<split>-<index:05d>` và ghi tăng dần từng batch (`flush()`) vào `baseline_predictions.jsonl` (bị `.gitignore` dưới `outputs/`).
- Nếu chạy mới mà không truyền `--resume`, runner từ chối ghi đè nếu đã có artifact.
- Khi truyền `--resume`:
  - Từ chối nếu `baseline_summary.json` đã hoàn tất hoặc `status == "success"`.
  - Xác minh `baseline_run_manifest.json` khớp: `benchmark_manifest_sha256`, `data_manifest_sha256`, `split`, `split_sha256`, `precision`, `batch_size`, `generation_params`, `model.identifier`, `model.requested_revision` (cùng `resolved_model_revision`/`tokenizer_revision` nếu đã có), `git` (`commit_sha`, `dirty`), `python_version` và phiên bản dependency thực tế.
  - Đối chiếu checksum SHA-256 của `baseline_predictions.jsonl` hiện có với `predictions_sha256` đã ghi ở lần chạy trước (nếu có), và kiểm tra song ánh từng dòng với split tham chiếu.
  - Bảo toàn `timing`, `memory` (max peak VRAM), `environment`, `model`, `quantization_config`, `generation_config_*` qua `resume_history`; nếu 100% predictions đã sinh trước khi `evaluation` lỗi, cho phép `--resume` hoàn tất `evaluation` mà giữ nguyên provenance suy luận cũ.
