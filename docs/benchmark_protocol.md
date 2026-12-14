# Protocol Benchmark VietNorm-QLoRA (Issue #11)

`benchmark_protocol_version`: **`v1-l4`** (`schema_version = "1"`).

## 1. Quản trị Split và chống rò rỉ

- Dữ liệu hợp lệ phải đạt `l4-v1` (`PASS` hoặc `PASS_WITH_WARNINGS`) và khớp `prepared_split_sha256` trên đĩa (`manifest.json`).
- **`dev` (`1.050` mẫu):** dùng để chọn prompt, kiểm tra tokenizer, giám sát training và chọn checkpoint (`#12` / `#14`).
- **`test` (`1.045` mẫu):** **chỉ dùng cho đánh giá cuối sau khi cấu hình đã khóa (`forbid_test_tuning = true`).** Tuyệt đối không dùng lỗi trên `test` để sửa prompt, ngưỡng, hyperparameter hoặc chọn checkpoint.

## 2. Hợp đồng mô hình và Generation Parameters cố định

Áp dụng thống nhất cho mọi hệ thống sinh văn bản (`#12` Untuned Qwen Baseline và `#14`/`#15` QLoRA Adapters):

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Pinned revision:** `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Prompt contract:** `SYSTEM_INSTRUCTION` cố định trong `src/vietnorm_qlora/prompt.py` (chat template chuẩn của tokenizer Qwen).
- **Decoding parameters (greedy deterministic):**
  - `do_sample: false`
  - `temperature: null`
  - `top_p: null`
  - `num_beams: 1`
  - `max_new_tokens: 256`
  - `repetition_penalty: 1.0`

## 3. Bộ Metric cố định và làm tròn

- **Basic metrics (`rounding = 6`):** `exact_match`, `cer`, `change_rate`.
- **ERR & Correction Events (`SPEC_VERSION = "2"`, `METHOD = "ERR theo công thức ViLexNorm, token Levenshtein theo quy ước dự án"`, `paper_compatible = false`):**
  - `err`, `ter_baseline`, `ter_system`, `precision`, `recall`, `tp`, `fp`, `fn`, `d_baseline`, `d_system`, với giới hạn DP mặc định `max_table_cells = 8_000_000`, `max_states = 5_000_000`, `on_limit = "status"`.
- **Semantic Preservation (`schema_version = "1"`, `taxonomy_version = "1"`):** `unchanged_subset` + `invariant_checks` + tách riêng `human_evaluation`.

## 4. Quy tắc Rerun & Invalidation

Một kết quả benchmark chỉ hợp lệ để so sánh khi giữ nguyên toàn bộ:
1. `benchmark_protocol_version` (`v1-l4`),
2. `data_manifest_sha256`, `dev_sha256` và `test_sha256`,
3. `system_instruction_sha256`, `base_model.revision` và `generation_params`,
4. `metric_spec` (phiên bản ERR, làm tròn, taxonomy bảo toàn).

Nếu bất kỳ thành phần nào trên thay đổi, các bảng so sánh cũ bị mất hiệu lực (`invalidated`) và mọi baseline (`Identity`, `Untuned Qwen`, `QLoRA`) phải được đánh giá lại dưới cùng protocol mới.

## 5. Bảo toàn dữ liệu bản quyền

- `identity_predictions.jsonl` và raw predictions của mọi model phải nằm trong thư mục `outputs/` đã được `.gitignore`, không commit vào Git.
- Chỉ file tổng hợp `benchmark_manifest.json` và `summary.json` (chỉ chứa số liệu tổng hợp, phiên bản và `predictions_sha256`, không chứa nội dung câu gốc) được phép lưu làm minh chứng công khai.
