# VietNorm-QLoRA 🇻🇳

**Bộ công cụ nghiên cứu mã nguồn mở cho các thí nghiệm fine-tuning một LLM nhỏ bằng QLoRA để chuẩn hóa văn bản tiếng Việt không trang trọng.**

**Trạng thái: research starter / pre-training.** Repository hiện cung cấp bộ đánh giá chạy được trên CPU, identity baseline, script chuẩn bị dữ liệu có seed cấu hình được và một công thức QLoRA thử nghiệm cho `Qwen/Qwen2.5-1.5B-Instruct`. Công thức GPU **chưa được xác minh end-to-end**. Repository chưa phát hành trained adapter, benchmark của model hoặc tuyên bố cải thiện chất lượng.

## Chức năng hướng tới

Input: `mik ko bt lm sao để đky môn học nx`  
Target: `Mình không biết làm sao để đăng ký môn học nữa.`

Cặp trên chỉ dùng để minh họa, **không phải annotation chính thức của ViLexNorm**. Mục tiêu là sửa viết tắt, teencode và lỗi chính tả trong khi giữ nguyên ý nghĩa, tên riêng và phần văn bản đã đúng.

## Vì sao có dự án này?

- Xây dựng pipeline dễ sử dụng cho bài toán chuẩn hóa văn bản tiếng Việt trên mạng xã hội.
- Hỗ trợ thí nghiệm QLoRA có thể tái lập với model mở cỡ nhỏ.
- Đánh giá minh bạch bằng identity baseline, exact match và character error rate (CER).
- Error Reduction Rate (ERR) và correction-event precision/recall theo [đặc tả dự án](docs/err_spec.md); chưa chứng minh tương thích với evaluator của bài báo.
- Demo tương tác và adapter tải xuống nằm trong roadmap, chưa được phát hành.

## Bắt đầu nhanh: không cần GPU hoặc dataset

Yêu cầu **Python 3.10+**.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check .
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

Chỉ chạy trên CUDA GPU phù hợp, ví dụ Colab T4 đã được cấp phát, trong một môi trường GPU tách biệt khỏi môi trường CPU dev (`envs/colab-t4-requirements.txt` / `envs/colab-t4.json` — bộ cấu hình tham chiếu chưa kiểm chứng end-to-end trên Colab T4, chưa phải lockfile tuyệt đối). Trên Colab, giữ nguyên `torch` có sẵn nếu thỏa `>=2.5,<2.10` và có CUDA, ngược lại cài `torch==2.8.0`. Không chạy công thức này trên máy chỉ có CPU hoặc máy có 8 GB RAM. Trước khi tải model hay training, chạy kiểm tra preflight không tải weights:

```bash
python scripts/train_qlora.py --train data/processed/train.jsonl --validation data/processed/dev.jsonl --preflight --preflight-out outputs/preflight_report.json
python scripts/train_qlora.py --train data/processed/train.jsonl --validation data/processed/dev.jsonl --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --out outputs/qwen15b-qlora --run-id smoke-01 --max-steps 2
```

Cờ `--max-steps` mặc định `-1` (giữ nguyên mọi thiết lập epoch mặc định); khi truyền số nguyên dương (ví dụ `--max-steps 2`), script chạy chế độ smoke test (`smoke_run=true`), bắt buộc chạy ít nhất một bước `evaluate()` trên `dev`, kiểm tra loss hữu hạn và ghi số bước thực tế vào `run_manifest.json`. Kết quả smoke test chỉ xác minh kỹ thuật, không dùng làm benchmark hay chạm `test`.

Mỗi run cấp phát độc quyền một thư mục riêng (`<out>/<run_id>/`) kèm `run_manifest.json` (ghi commit SHA, cấu hình, SHA-256 manifest/split, package versions, GPU/VRAM theo từng phạm vi toàn run vs quá trình training, tham số logic qua `get_nb_trainable_parameters` tách biệt với kích thước lưu trữ 4-bit, `total_run_seconds`/`model_load_seconds`/`train_seconds`/`save_seconds`, checksum artifact và trạng thái `running`/`success`/`failed`/`interrupted`). Flag `--preflight-out` lưu tách biệt báo cáo preflight (kể cả khi FAIL) mà không ghi đè hay tạo checkpoint khi data gate từ chối. Script từ chối symlink/ghi đè thư mục run đã có dữ liệu và không lưu raw dataset text hay token/secrets vào manifest. Không commit checkpoint, adapter hoặc predictions chứa corpus hạn chế lên Git.

Script từ chối chạy (exit code `2`) nếu `manifest.json` cạnh file `--train` không có audit `PASS` hoặc `PASS_WITH_WARNINGS` khớp chính sách `l4-v1` và SHA-256 của file train và dev, với dev/test đúng bản do `prepare_data.py` ghi và threshold near-duplicate không quá `0.85`. Dùng `--manifest` để chỉ định manifest khác; xem [DATA.md](DATA.md).

Script hiện dùng 4-bit NF4 BitsAndBytes, PEFT LoRA rank 16 và TRL `SFTTrainer`. API của Transformers, TRL hoặc PEFT có thể thay đổi; công thức chưa được xác minh end-to-end. Không thay đổi hyperparameters hoặc base model mà không ghi nhận đó là một biến thí nghiệm riêng.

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
