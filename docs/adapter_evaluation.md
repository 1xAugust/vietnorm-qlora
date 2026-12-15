# Đánh giá QLoRA Adapters & Phân tích lỗi có kiểm soát (Issue #15)

Runner `scripts/eval_adapter.py` (`src/vietnorm_qlora/adapter_evaluator.py`) đánh giá ba adapter đã chọn từ Issue `#14` (`1k/3k/5k`) trên cùng giao thức với Identity (`#11`) và Untuned Qwen Baseline (`#12`).

## 1. Hợp đồng đánh giá cố định & kiểm tra provenance

- **Dùng chung `src/vietnorm_qlora/inference.py`:** `Qwen/Qwen2.5-1.5B-Instruct` `@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, NF4 (`load_in_4bit=true`, `double_quant=true`, `fp16` compute), `apply_chat_template(tokenize=False, add_generation_prompt=True)`, `add_special_tokens=False`, `padding_side="left"`, `attention_mask`, giữ nguyên multi-EOS `[151645, 151643]`, greedy (`do_sample=false`, `num_beams=1`, `max_new_tokens=256`, `repetition_penalty=1.0`), `batch_size=4`.
- **Khóa provenance adapter (`benchmarks/v1-l4/selected_adapters_1k_3k_5k.json`):** trước khi import `torch`/`peft`/`transformers`, kiểm tra SHA-256 của `adapter_model.safetensors`, `adapter_config.json`, `benchmark_manifest.json` (`9FA52B94...`) và `dev.jsonl`/`test.jsonl`.
- **Một base model + adapter tại một thời điểm:** giải phóng hoàn toàn `peft_model`, `base_model`, `tokenizer` và gọi `torch.cuda.empty_cache()` trong `finally`.

## 2. Resume, phân tích lỗi & tái tính trên CPU

- `--resume` xác minh `benchmark_manifest_sha256`, `split`, `split_sha256`, `subset_size`, `adapter` hashes, `batch_size`, `precision`, `git` (`commit_sha`, `dirty`), `python_version`, phiên bản package và `predictions_sha256` trước khi tiếp tục hoặc hoàn tất evaluation trên CPU.
- `summarize_error_buckets()` sinh tệp `adapter_error_buckets.json` **không chứa raw text**: đếm `under_normalized_unchanged_count`, `partial_fix_incomplete_count`, `over_normalized_or_regressed_count`, `unchanged_subset_over_normalized_count`, `meaning_drift_risk_heuristic_count`, vi phạm/chèn thừa `numbers`/`proper_nouns`/`punctuation`/`urls`/`emojis`, và so sánh với baseline (`--compare-predictions`).
- Chế độ `--recompute-from-predictions` cho phép tái tính chính xác toàn bộ metric + error buckets trên CPU từ file `adapter_predictions.jsonl` riêng tư (không commit vào Git).
