# VietNorm-QLoRA 🇻🇳

**Bộ công cụ nghiên cứu mã nguồn mở cho các thí nghiệm fine-tuning một LLM nhỏ bằng QLoRA để chuẩn hóa văn bản tiếng Việt không trang trọng.**

**Trạng thái: đã hoàn tất thực nghiệm QLoRA 1k/3k/5k, đánh giá có kiểm soát & demo Gradio trên Google Colab NVIDIA Tesla T4; mã nguồn MIT; bản `v0.1.1` bổ sung tải adapter đã nghiệm thu từ Release theo xác nhận của maintainer.** Repository cung cấp pipeline chuẩn bị dữ liệu và audit `ngxtnhi/ViLexNorm` không rò rỉ dữ liệu, đặc tả metric `ERR v2` & `Semantic Preservation v1.1`, protocol benchmark khóa `v1-l4`, script huấn luyện/đánh giá QLoRA 4-bit NF4 cho `Qwen/Qwen2.5-1.5B-Instruct` và báo cáo kết quả đã xác minh bằng tái tính CPU trên `6/6` run thực nghiệm. Chi tiết kết quả và mô hình xem [MODEL_CARD.md](MODEL_CARD.md) và [docs/results_summary.md](docs/results_summary.md).

## Chạy thử dành cho giảng viên

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1xAugust/vietnorm-qlora/blob/v0.1.1/notebooks/vietnorm_qlora_t4_gradio_demo.ipynb)

1. Mở notebook, chọn GPU T4 (runtime 2026.01, Python 3.10–3.12).
2. Chọn **Run all**. Notebook tự tải Qwen gốc và ba adapter đã huấn luyện từ [Release v0.1.1](https://github.com/1xAugust/vietnorm-qlora/releases/tag/v0.1.1), kiểm tra SHA-256 rồi mở Gradio.
3. Nhập câu tiếng Việt cần chuẩn hóa, chọn Qwen gốc hoặc QLoRA 1k/3k/5k. Không cần dataset hay huấn luyện lại.

Nếu Release chưa có asset hoặc tải thất bại, notebook **dừng rõ lỗi**; không tự chuyển sang Qwen gốc. Có thể chọn chế độ `manual` (upload ZIP) hoặc `base_only` (Qwen gốc). Xem [hướng dẫn chi tiết](docs/gradio_demo.md). Kiểm thử mã nguồn trên CPU vẫn theo mục Bắt đầu nhanh.

## Chức năng hướng tới

Input: `mik ko bt lm sao để đky môn học nx`  
Target: `Mình không biết làm sao để đăng ký môn học nữa.`

Cặp trên chỉ dùng để minh họa, **không phải annotation chính thức của ViLexNorm**. Mục tiêu là sửa viết tắt, teencode và lỗi chính tả trong khi giữ nguyên ý nghĩa, tên riêng và phần văn bản đã đúng.

## Vì sao có dự án này?

- Xây dựng pipeline dễ sử dụng cho bài toán chuẩn hóa văn bản tiếng Việt trên mạng xã hội.
- Hỗ trợ thí nghiệm QLoRA có thể tái lập với model mở cỡ nhỏ.
- Đánh giá minh bạch bằng identity baseline, exact match và character error rate (CER).
- Error Reduction Rate (ERR) và correction-event precision/recall theo [đặc tả dự án](docs/err_spec.md); chưa chứng minh tương thích với evaluator của bài báo.
- Ba LoRA adapter (`1k/3k/5k`) đã được huấn luyện và đánh giá trên Tesla T4 theo [selected_adapters_1k_3k_5k.json](benchmarks/v1-l4/selected_adapters_1k_3k_5k.json); weight adapter không được commit vào Git (xem quy định giấy phép ở [DATA.md](DATA.md)).
- Notebook tái lập thực nghiệm nằm tại [notebooks/vietnorm_qlora_reproducible_t4.ipynb](notebooks/vietnorm_qlora_reproducible_t4.ipynb).

## Kết quả thực nghiệm đã xác minh (Held-out Test, `N = 1.045`)

Đánh giá dưới cùng protocol khóa [benchmarks/v1-l4/benchmark_manifest.json](benchmarks/v1-l4/benchmark_manifest.json) (`SHA-256: 9FA52B94...`, `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa79`, NF4, FP16 compute, greedy decoding, `batch_size=4`, `max_new_tokens=256`), tái tính xác minh trên CPU:

| Hệ thống | Exact Match ↑ | CER ↓ | ERR (v2) ↑ | $D_s$ ↓ | Precision / Recall | Tham số cập nhật |
|---|---:|---:|---:|---:|---|---:|
| Identity Baseline (`#11`) | `0.000000` (0) | `0.099024` | `0.000000` | `2,404` | `null` / `0.000000` | — |
| Untuned Qwen2.5-1.5B (`#12`) | `0.025837` (27) | `0.347757` | `-1.413894` | `5,803` | `0.054809` / `0.108569` | `0` |
| QLoRA 1,000 (`ckpt-250`) | `0.407656` (426) | `0.058118` | `0.485441` | `1,237` | `0.630755` / `0.586938` | `1.1820%` (FP32) |
| QLoRA 3,000 (`ckpt-750`) | `0.543541` (568) | `0.037551` | `0.641847` | `861` | `0.772328` / `0.694260` | `1.1820%` (FP32) |
| **QLoRA 5,000 (`ckpt-1250`)** | **`0.589474` (616)** | **`0.033049`** | **`0.688020`** | **`750`** | **`0.792243` / `0.739185`** | **`1.1820%` (FP32)** |

> Lưu ý: kết quả đo trên 1 hạt giống (`seed=42`) với số optimizer steps tỷ lệ kích thước tập train (`250/750/1250`), chưa kiểm định ý nghĩa thống kê đa seed; `ERR v2` là quy ước nội bộ (`paper_compatible=false`); `l4-v1` giữ 2 cảnh báo near-duplicate `dev-test`. Chi tiết Dev, VRAM và phân tích lỗi xem [docs/results_summary.md](docs/results_summary.md).

## Bắt đầu nhanh: không cần GPU hoặc dataset

Yêu cầu **Python 3.10+**.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m vietnorm_qlora baseline "mik ko bt lm sao"
python -m vietnorm_qlora evaluate --file data/examples.jsonl
```

Lệnh `baseline` cố ý **không sửa** input; đây là đối chứng leave-as-is. File `data/examples.jsonl` chỉ chứa dữ liệu tổng hợp để kiểm thử code, không phải benchmark hoặc kết quả nghiên cứu.

## Chuẩn bị dữ liệu nghiên cứu ViLexNorm

ViLexNorm là corpus của bên thứ ba theo giấy phép **CC BY-NC-SA 4.0**, không thuộc giấy phép MIT của repository này. Không có hàng dữ liệu ViLexNorm nào được đóng gói trong repository. Phải kiểm tra quyền sử dụng, attribution và revision trước khi tải, phân phối lại hoặc triển khai. Xem [DATA.md](DATA.md).

```bash
python scripts/prepare_data.py \
  --revision "1070c6b9b00830fad278f48d9797df9ae1c942ac" \
  --output-dir data/processed \
  --filter-l4 \
  --subset-sizes 1000 3000 5000 \
  --audit
```

Mặc định script tải 3 file split chính thức (`train.csv`, `dev.csv`, `test.csv`) từ repository của tác giả `ngxtnhi/ViLexNorm` (commit `1070c6b9b00830fad278f48d9797df9ae1c942ac`, 10.467 cặp: 8.372/1.050/1.045) hoặc đọc cục bộ qua `--csv-dir`. Bản mirror Hugging Face `visolex/ViLexNorm` (`bde58f9`, 10.463 hàng) không còn cột `type` nên không dùng để tách split mặc định; với các nguồn Hugging Face có đủ `type`, dùng `--source hf`.

Script ghi mọi file JSONL ở UTF-8 LF (`\n`), tạo `manifest.json` tại thư mục gốc và các thư mục con `subsets/1000/`, `subsets/3000/`, `subsets/5000/` theo quan hệ lồng nhau `1000 ⊂ 3000 ⊂ 5000` từ cùng một permutation (`--seed 42`). Cờ `--filter-l4` giữ nguyên `dev`/`test` gốc, chỉ lọc tất định ở `train` (loại bản trùng cặp nội bộ và mẫu `train` trùng hoặc near-duplicate `>= 0.85` với `original` của `dev`/`test`). Mỗi subset có `manifest.json` và `audit_report.json` riêng, nằm trong thư mục được Git bỏ qua.

## Kiểm tra duplicate và data leakage

Sau khi chuẩn bị các split, chạy audit bắt buộc để phát hiện duplicate nội bộ và data leakage chéo split trước khi huấn luyện hoặc benchmark:

```bash
python scripts/audit_data.py --data-dir data/processed --update-manifest
# hoặc dùng CLI tiện ích:
python -m vietnorm_qlora audit --data-dir data/processed
```

Pipeline audit kiểm tra deterministic:
- Trùng lặp nội bộ từng split: trùng cặp đầy đủ `(original, normalized)`, cùng `original` nhưng khác `normalized` (`inconsistent_target`), và near-duplicate;
- Trùng lặp chéo split giữa `train-dev`, `train-test`, `dev-test`: exact `original`, exact `normalized`, exact full pair, `inconsistent_target`, và near-duplicate input;
- Near-duplicate Unicode tiếng Việt: chuẩn hóa Unicode NFC, case-folding, gộp khoảng trắng thừa và tính normalized Levenshtein similarity với threshold mặc định `0.85` (cấu hình được qua `--near-threshold`);
- An toàn dữ liệu: báo cáo tổng hợp chỉ xuất số lượng count, mặc định không để lộ raw text của dataset;
- Exit behavior: trả exit code `0` khi sạch (`PASS`) hoặc chỉ còn cảnh báo `near_duplicate_original` giữa `dev-test` dưới chính sách đã duyệt `l4-v1` (`PASS_WITH_WARNINGS`), trả `1` khi phát hiện leakage/collision bị cấm (`FAIL`), `2` khi thiếu/thừa/rỗng split hoặc sai schema.
- `prepare_data.py --audit` audit toàn bộ split trước khi cắt subset; nếu `FAIL` thì không ghi file và trả exit code `1`, trừ khi dùng `--allow-leakage`.

## Huấn luyện QLoRA (GPU / thử nghiệm)

- Bộ cấu hình tham chiếu cho GPU tại [envs/colab-t4-requirements.txt](envs/colab-t4-requirements.txt) và [envs/colab-t4.json](envs/colab-t4.json) đã kiểm chứng thực tế trên Google Colab Tesla T4 (Runtime 2026.01, Python 3.12.12, PyTorch 2.9.0+cu126, Transformers 4.57.6, TRL 0.29.1, PEFT 0.18.1, BitsAndBytes 0.49.2), kèm ép kiểu trainable adapter sang `float32` sau `SFTTrainer` để tương thích FP16 `GradScaler` trên T4 (`src/vietnorm_qlora/dtype_guard.py`). Không chạy công thức GPU này trên máy CPU hoặc 8 GB RAM. Trước khi tải model hay training, chạy kiểm tra preflight không tải weights:

```bash
python scripts/train_qlora.py --train data/processed/train.jsonl --validation data/processed/dev.jsonl --preflight --preflight-out outputs/preflight_report.json
python scripts/train_qlora.py --train data/processed/train.jsonl --validation data/processed/dev.jsonl --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --out outputs/qwen15b-qlora --run-id smoke-01 --max-steps 2
```

Cờ `--max-steps` mặc định `-1` (giữ nguyên mọi thiết lập epoch mặc định); khi truyền số nguyên dương (ví dụ `--max-steps 2`), script chạy chế độ smoke test (`smoke_run=true`), bắt buộc chạy ít nhất một bước `evaluate()` trên `dev`, kiểm tra loss hữu hạn và ghi số bước thực tế vào `run_manifest.json`. Kết quả smoke test chỉ xác minh kỹ thuật, không dùng làm benchmark hay chạm `test`.

Mỗi run cấp phát độc quyền một thư mục riêng (`<out>/<run_id>/`) kèm `run_manifest.json` (ghi commit SHA, cấu hình, SHA-256 manifest/split, package versions, GPU/VRAM theo từng phạm vi toàn run vs quá trình training, tham số logic qua `get_nb_trainable_parameters` tách biệt với kích thước lưu trữ 4-bit, `total_run_seconds`/`model_load_seconds`/`train_seconds`/`save_seconds`, checksum artifact và trạng thái `running`/`success`/`failed`/`interrupted`). Flag `--preflight-out` lưu tách biệt báo cáo preflight (kể cả khi FAIL) mà không ghi đè hay tạo checkpoint khi data gate từ chối. Script từ chối symlink/ghi đè thư mục run đã có dữ liệu và không lưu raw dataset text hay token/secrets vào manifest. Không commit checkpoint, adapter hoặc predictions chứa corpus hạn chế lên Git.

Script từ chối chạy (exit code `2`) nếu `manifest.json` cạnh file `--train` không có audit `PASS` hoặc `PASS_WITH_WARNINGS` khớp chính sách `l4-v1` và SHA-256 của file train và dev, với dev/test đúng bản do `prepare_data.py` ghi và threshold near-duplicate không quá `0.85`. Dùng `--manifest` để chỉ định manifest khác; xem [DATA.md](DATA.md).

Script hiện dùng 4-bit NF4 BitsAndBytes, PEFT LoRA rank 16 và TRL `SFTTrainer`; pipeline huấn luyện và đánh giá QLoRA 1k/3k/5k trên Google Colab NVIDIA Tesla T4 đã được xác minh thực tế (xem [docs/results_summary.md](docs/results_summary.md) và [MODEL_CARD.md](MODEL_CARD.md)). API của Transformers, TRL hoặc PEFT vẫn có thể thay đổi theo phiên bản; không thay đổi hyperparameters hoặc base model mà không ghi nhận đó là một biến thí nghiệm riêng.

## Đánh giá (evaluation)

```bash
# JSONL held-out gồm các trường original, normalized và prediction
python -m vietnorm_qlora evaluate --file data/examples.jsonl
```

Output JSON gồm:

- `count`, `exact_match`, `cer`, `change_rate`: so sánh chuỗi thô;
- `err_metrics`: ERR theo công thức ViLexNorm ([Nguyen et al., 2024](https://aclanthology.org/2024.eacl-long.85/)) với token Levenshtein theo quy ước dự án, `correction_event_precision`/`correction_event_recall`, count thô và status. Định nghĩa đầy đủ nằm ở [docs/err_spec.md](docs/err_spec.md).

Khớp correction events có giới hạn tài nguyên cho mỗi câu. Nếu có record vượt giới hạn, các giá trị correction-event của cả corpus là `null` với status `resource_limit_exceeded`; ERR và TER vẫn tính đủ mọi record.

```bash
python -m vietnorm_qlora evaluate --file data/examples.jsonl --no-correction-events
python -m vietnorm_qlora evaluate --file data/examples.jsonl --max-match-cells 8000000 --max-match-states 5000000 --on-match-limit error
```

Giới hạn:

- Metric tách token bằng NFC và khoảng trắng, phân biệt hoa/thường, độc lập với tokenizer của Qwen.
- Giá trị không xác định là `null` kèm status; không thay bằng 0. ERR không bị chặn dưới.
- Tác giả ViLexNorm không công bố evaluator, nên kết quả **không** được gọi là paper-compatible và precision/recall không được so trực tiếp với Bảng 3 của bài báo.
- TP lấy mức khớp lớn nhất giữa các alignment tối ưu nên có thể lạc quan khi token lặp; metric không đo tương đương ngữ nghĩa.

## Trạng thái và đóng góp

Tiến độ nghiên cứu được quản lý duy nhất trong [ROADMAP.md](ROADMAP.md). Quy trình đóng góp nằm tại [CONTRIBUTING.md](CONTRIBUTING.md); quy tắc dành cho coding agent nằm tại [AGENTS.md](AGENTS.md).

Nguồn dataset và bài báo gốc:

- https://huggingface.co/datasets/visolex/ViLexNorm
- https://github.com/ngxtnhi/ViLexNorm
- Nguyen et al. (2024), EACL: https://aclanthology.org/2024.eacl-long.85/

**Code license:** MIT, xem [LICENSE](LICENSE). **Dataset license:** CC BY-NC-SA 4.0. Model, checkpoint và adapter có thể chịu thêm điều kiện giấy phép; việc code là mã nguồn mở không làm cho training data hoặc model artifact tự động được phép sử dụng thương mại.
