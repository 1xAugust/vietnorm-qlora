# Protocol Benchmark VietNorm-QLoRA (Issue #11)

`benchmark_protocol_version`: **`v1-l4`** (`schema_version = "1"`).

## 1. Tách biệt đóng băng protocol và đánh giá

1. **Bước đóng băng duy nhất (`freeze`):** sinh một file `benchmark_manifest.json` duy nhất từ bộ dữ liệu đã qua kiểm toán `l4-v1` (cấm ghi đè nếu file đã tồn tại).
2. **Dùng chung một protocol cho toàn bộ thực nghiệm:** cùng một `benchmark_manifest.json` (chung `parent_manifest_sha256`, `splits.dev`, `splits.test`, `base_model`, `generation_params`, `prompt_contract` và `metric_spec`) được dùng thống nhất cho `Identity Baseline`, `Untuned Qwen Baseline` (`#12`) và các adapter huấn luyện trên nested subsets `1k`, `3k`, `5k` (`#14`, `#15`).

## 2. Xác minh hợp đồng & prediction trước khi tính điểm

- Evaluator (`evaluate_predictions_file` và `run_identity_baseline`) kiểm tra đầy đủ:
  - Tương thích của `benchmark_manifest.json`: `schema_version`, `protocol_version`, `audit_policy_version`, `audit_status`, `split_governance`, `base_model`, `prompt_contract.system_instruction_sha256`, `generation_params` và toàn bộ `metric_spec` (ERR spec `v2`, làm tròn `6`, `MatchLimits`, `preservation` `v1.1`). Mọi sai lệch đều bị từ chối thay vì tạo summary gây hiểu nhầm.
  - SHA-256 và số dòng thực tế của `dev.jsonl` / `test.jsonl` khớp với `benchmark_manifest`.
  - Song ánh 1-1 trên từng dòng predictions: có đủ `id`, `original`, `normalized`, `prediction` kiểu `str`; không trùng `id`, không thiếu `id`, không `id` ngoài split; `original` và `normalized` của mọi `id` khớp chính xác từng ký tự với split tham chiếu.
- Cấm ghi đè `benchmark_manifest.json`, `predictions.jsonl` hoặc `summary.json` đã hoàn chỉnh.

## 3. Quản trị Split, Generation & Rerun

- **`dev` (`1.050` mẫu):** chọn prompt, kiểm tra tokenizer và chọn checkpoint.
- **`test` (`1.045` mẫu):** chỉ đánh giá cuối sau khi khóa cấu hình (`forbid_test_tuning = true`).
- **Base model & Generation:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), `do_sample=false`, `num_beams=1`, `max_new_tokens=256`, `repetition_penalty=1.0`, `SYSTEM_INSTRUCTION` cố định.
- **Invalidation:** thay đổi bất kỳ mục nào trong protocol, `parent_manifest_sha256`, `dev`/`test` SHA-256, prompt hoặc metric sẽ làm mất hiệu lực các bảng so sánh cũ.

## 4. Không công bố dữ liệu bản quyền

- Raw predictions (`*.jsonl`) lưu trong `outputs/` đã `.gitignore`, không commit vào Git; chỉ lưu `benchmark_manifest.json` và `summary.json` không chứa câu thô.
