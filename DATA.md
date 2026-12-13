# Nguồn gốc và quy tắc sử dụng dữ liệu

## Nguồn ViLexNorm

Dataset nguồn là **ViLexNorm**, corpus cho bài toán chuẩn hóa từ vựng tiếng Việt:

- Repository của tác giả: https://github.com/ngxtnhi/ViLexNorm
- Bản mirror trên Hugging Face: https://huggingface.co/datasets/visolex/ViLexNorm
- Bài báo: https://aclanthology.org/2024.eacl-long.85/

ViLexNorm được phát hành theo **CC BY-NC-SA 4.0**. Dataset **không thuộc giấy phép MIT** chỉ vì code của dự án dùng MIT. Không sao chép toàn bộ corpus vào repository công khai và không mặc định coi dataset là phù hợp cho mục đích thương mại. Trước khi phân phối lại hoặc triển khai, phải kiểm tra attribution, provenance, quyền sử dụng và các điều kiện áp dụng. Model được training từ corpus có thể cần đánh giá pháp lý và chính sách riêng.

## Revision và cấu trúc split

Bản Hugging Face hợp nhất dữ liệu vào một split vật lý và dùng trường `type` để biểu diễn membership `train`, `dev` và `test`. Metadata hiển thị ở upstream từng có khác biệt về tên split và số hàng; vì vậy mỗi thí nghiệm phải ghi lại:

- dataset identifier và revision/commit chính xác;
- fingerprint hoặc checksum nếu công cụ cung cấp;
- các giá trị duy nhất của trường `type` và số hàng theo từng giá trị;
- số lượng hàng sau khi lọc, loại trùng hoặc lấy subset;
- command và seed đã dùng để tạo dữ liệu đầu vào.

Pin revision bằng commit SHA đầy đủ thay vì dùng nhánh di động:

```bash
python scripts/prepare_data.py \
  --revision "<full ViLexNorm commit SHA>" \
  --output-dir data/processed \
  --max-train 3000 \
  --seed 42
```

`data/processed/manifest.json` ghi dataset identifier, revision được yêu cầu, revision đã resolve
khi loader cung cấp được, fingerprint, seed, `max_train`, schema đầu vào, các giá trị `type` duy
nhất và count trước/sau subset cho cả `train`, `dev` và `test`. Manifest không chứa nội dung hàng
corpus; nếu loader không cung cấp revision đã resolve và giá trị yêu cầu không phải full commit
SHA thì trường `resolved_revision` là `null`.

Không thay đổi schema, ý nghĩa trường hoặc membership của split mà không có Issue, đánh giá tác động và cập nhật tài liệu. Output mặc định của `scripts/prepare_data.py` nằm tại `data/processed/` và không được commit.

## Phòng tránh data leakage

- Chỉ dùng `train` để fit parameters; dùng `dev` để chọn checkpoint, prompt hoặc hyperparameters.
- Không dùng `test` để điều chỉnh prompt, chọn checkpoint, quyết định stopping hoặc sửa pipeline dựa trên từng mẫu.
- Chỉ chạy đánh giá cuối trên `test` sau khi cấu hình đã được cố định.
- Bắt buộc chạy audit kiểm tra duplicate và cross-split leakage trên dữ liệu cục bộ trước khi benchmark hoặc huấn luyện:
  ```bash
  python scripts/audit_data.py --data-dir data/processed --update-manifest
  ```
- **Quy trình và phân loại collision**:
  - **Internal duplicate (nội bộ split)**: kiểm tra duplicate full pair `(original, normalized)` trong từng split, và phát hiện trường hợp cùng `original` nhưng `normalized` khác nhau (`inconsistent_target`).
  - **Cross-split leakage (chéo split)**: kiểm tra các cặp `train-dev`, `train-test`, `dev-test` theo:
    - `exact_full_pair`: trùng cả `original` và `normalized`;
    - `exact_original`: trùng input `original`;
    - `inconsistent_target`: cùng input `original` nhưng khác target `normalized`;
    - `exact_normalized`: trùng target `normalized`;
    - `near_duplicate_original`: near-duplicate giữa các input chéo split.
  - **Phương pháp near-duplicate cho tiếng Việt**:
    - Chuẩn hóa canonical Unicode NFC (`unicodedata.normalize('NFC', ...)`), lowercasing và gộp khoảng trắng liên tiếp;
    - Đo độ tương đồng bằng normalized Levenshtein similarity: $1.0 - \frac{\text{edit\_distance}}{\max(\text{len}_1, \text{len}_2)}$;
    - Threshold mặc định là `0.85` (cấu hình được qua `--near-threshold`).
  - **Bảo mật và an toàn dữ liệu**: báo cáo mặc định không xuất nội dung raw text của hàng dữ liệu nhằm tuân thủ điều kiện bản quyền ViLexNorm và tránh rò rỉ dữ liệu.
  - **Trạng thái và exit code**: fixture/split sạch trả trạng thái `PASS` và exit code `0`; nếu phát hiện duplicate/leakage, trả trạng thái `FAIL` và exit code `1`. Thiếu split, thừa split hoặc split rỗng là lỗi (exit code `2`), không phải `PASS`.
  - **Audit khi chuẩn bị dữ liệu**: `prepare_data.py --audit` kiểm tra toàn bộ split trước khi cắt `--max-train` và trước khi ghi file. Nếu `FAIL`, không file nào được ghi và exit code là `1`; file cũ trong thư mục output được giữ nguyên. `--allow-leakage` cho phép ghi nhưng manifest vẫn ghi `FAIL`.
  - **Ngưỡng**: so sánh bằng số hữu tỉ chính xác, nên cặp có độ tương đồng đúng bằng ngưỡng được tính là near-duplicate.
  - **Ghi nhận vào manifest**: cờ `--update-manifest` ghi cấu hình near-duplicate, trạng thái audit và số lượng collision trực tiếp vào `manifest.json`. `audit_scope` là `before_subset` (toàn bộ split, từ `prepare_data.py`) hoặc `split_files` (file trên đĩa, từ `audit_data.py`); lần ghi sau thay lần ghi trước. `split_sha256` là SHA-256 của từng file split; riêng `before_subset`, audit chạy trên toàn bộ split còn hash là của file đã ghi sau `--max-train`.
  - **Gắn dev/test**: `prepare_data.py` luôn ghi `prepared_split_sha256` cho dev và test, kể cả khi không dùng `--audit`. `--update-manifest` từ chối (exit code `2`, không ghi manifest hay report) nếu dev hoặc test khác bản gốc, dù truyền bằng `--dev`/`--test` hay thay file trên đĩa. Train không bị ràng buộc để có thể audit subset. Manifest cũ phải chạy lại `prepare_data.py`.
  - **Chặn khi huấn luyện**: `train_qlora.py` đọc `manifest.json` cạnh file `--train` (hoặc `--manifest`) và từ chối với exit code `2`, trước khi import thư viện GPU, nếu thiếu manifest hoặc audit, audit không `PASS`, file train/dev không khớp `split_sha256`, hash dev/test trong audit khác `prepared_split_sha256`, threshold lớn hơn `0.85` (giá trị thấp hơn là chặt hơn), hoặc cấu hình near-duplicate khác mặc định. Chỉ so hash của test trong manifest, không mở file test. Đường dẫn tuyệt đối của file train/dev không được chứa `*`, `?`, `[`, `]`, `{`, `}` hoặc `::`, vì `load_dataset` có thể hiểu là mẫu file và đọc file khác. Không có cờ bỏ qua. Subset tạo riêng cần manifest và audit riêng. Kiểm tra này chống nhầm lẫn, không chống việc cố ý sửa manifest.
- Không đưa nội dung dataset có giấy phép hạn chế hoặc dữ liệu cá nhân vào Issue, log, fixture, prompt mẫu hay Pull Request.

## Fixture trong repository

`data/examples.jsonl` là dữ liệu tổng hợp nguyên gốc, chỉ dùng để kiểm thử CLI và metric. File này không phải benchmark dataset và kết quả trên file không được trình bày như kết quả nghiên cứu.

Mọi dữ liệu mới được đề xuất đưa vào repository phải có provenance, license, mục đích sử dụng và xác nhận không chứa thông tin cá nhân hoặc nội dung không được phép công bố.
