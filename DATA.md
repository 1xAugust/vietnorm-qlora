# Nguồn gốc và quy tắc sử dụng dữ liệu

## Nguồn ViLexNorm

Dataset nguồn là **ViLexNorm**, corpus cho bài toán chuẩn hóa từ vựng tiếng Việt:

- Repository của tác giả: https://github.com/ngxtnhi/ViLexNorm
- Bản mirror trên Hugging Face: https://huggingface.co/datasets/visolex/ViLexNorm
- Bài báo: https://aclanthology.org/2024.eacl-long.85/

ViLexNorm được phát hành theo **CC BY-NC-SA 4.0**. Dataset **không thuộc giấy phép MIT** chỉ vì code của dự án dùng MIT. Không sao chép toàn bộ corpus vào repository công khai và không mặc định coi dataset là phù hợp cho mục đích thương mại. Trước khi phân phối lại hoặc triển khai, phải kiểm tra attribution, provenance, quyền sử dụng và các điều kiện áp dụng.

### Quyết định bằng văn bản về giấy phép và quyền phân phối adapter

- **Mã nguồn repository (`vietnorm-qlora`):** Giấy phép **MIT** ([LICENSE](LICENSE)).
- **Mô hình nền (`Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`):** Giấy phép **Apache License 2.0** theo model card chính thức trên Hugging Face.
- **Dữ liệu huấn luyện/đánh giá (`ngxtnhi/ViLexNorm` @ `1070c6b9b00830fad278f48d9797df9ae1c942ac`):** Giấy phép **CC BY-NC-SA 4.0** (phi thương mại, ghi công nguồn và chia sẻ tương thích).
- **Quyết định thận trọng đối với trained LoRA adapters (`1k/3k/5k`):** Giấy phép của bộ dữ liệu **không mặc nhiên đồng nhất hay tự động quyết định tư cách pháp lý cho trọng số mô hình** sau huấn luyện; việc xem trọng số LoRA là tác phẩm phái sinh hay chỉ chịu ràng buộc đạo đức/nghiên cứu theo CC BY-NC-SA 4.0 cần được rà soát pháp lý riêng trước bất kỳ đợt phát hành công khai nào. Vì vậy, theo quyết định quản trị thận trọng của dự án, các adapter không được phát hành dưới giấy phép **MIT**, không cấp quyền sử dụng thương mại, và các tệp `.safetensors`, checkpoint, raw predictions JSONL cũng như các split ViLexNorm **không** được commit lên GitHub; checksum và provenance của ba adapter đã nghiệm thu được khóa tại [benchmarks/v1-l4/selected_adapters_1k_3k_5k.json](benchmarks/v1-l4/selected_adapters_1k_3k_5k.json).

## Revision và cấu trúc split

Repository chính thức của tác giả (`ngxtnhi/ViLexNorm`, commit `1070c6b9b00830fad278f48d9797df9ae1c942ac`) phân phối sẵn ba tệp CSV `data/train.csv` (`8.372` mẫu), `data/dev.csv` (`1.050` mẫu) và `data/test.csv` (`1.045` mẫu), tổng `10.467` cặp với cột `original` và `normalized`.

Kiểm tra trực tiếp bản mirror Hugging Face `visolex/ViLexNorm` (commit `bde58f93bb307f06e7fd127bb9ec2afecc696db8` và `1f1a6680`) cho thấy tệp `ViLexNorm.csv` chỉ có `10.463` hàng và **không còn cột `type`** dù dataset card từng mô tả cột này. Vì vậy, `scripts/prepare_data.py` mặc định nạp trực tiếp ba split chính thức từ `ngxtnhi/ViLexNorm` (hoặc từ thư mục cục bộ `--csv-dir`), chỉ dùng `--source hf` khi làm việc với nguồn Hugging Face có đủ trường `type`.

Mỗi thí nghiệm phải ghi lại:

- dataset identifier và revision/commit chính xác;
- `source_csv_sha256` của từng tệp nguồn (hoặc `fingerprint` nếu nạp qua Hugging Face `datasets`);
- các giá trị split và số hàng trước/sau lọc L4 và trước/sau lấy subset;
- command, `seed`, chính sách lọc và quan hệ nested subset.

Pin revision bằng commit SHA đầy đủ thay vì dùng nhánh di động:

```bash
python scripts/prepare_data.py \
  --revision "1070c6b9b00830fad278f48d9797df9ae1c942ac" \
  --output-dir data/processed \
  --filter-l4 \
  --subset-sizes 1000 3000 5000 \
  --seed 42 \
  --audit
```

`data/processed/manifest.json` là manifest cha bất biến (không bị ghi đè sau khi tạo subset); khi dùng `--subset-sizes 1000 3000 5000` (bắt buộc kèm `--audit` và cấm `--allow-leakage`), danh mục liên kết subset và SHA-256 `manifest.json` được ghi vào `data/processed/subsets_index.json`, còn mỗi `data/processed/subsets/<k>/manifest.json` tham chiếu chính xác SHA-256 của manifest cha bất biến. Nếu dùng `--csv-dir` cục bộ và khai báo revision chính thức `1070c6b9b00830fad278f48d9797df9ae1c942ac`, cả ba CSV phải khớp SHA-256 chính thức; CSV tùy chỉnh bắt buộc dùng `--dataset` riêng và có `resolved_revision = null`. Toàn bộ JSONL được ghi với mã hóa UTF-8 và xuống dòng LF (`\n`) nhất quán giữa Windows và Linux.

Không thay đổi schema, ý nghĩa trường hoặc membership của `dev`/`test` mà không có Issue, đánh giá tác động và cập nhật tài liệu. Output mặc định nằm tại `data/processed/` và không được commit.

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
  - **Trạng thái và exit code (chính sách `l4-v1`)**:
    - `PASS` (exit `0`): không có va chạm bị chặn và không có cảnh báo `near_duplicate_original` giữa `dev-test`;
    - `PASS_WITH_WARNINGS` (exit `0`): không còn trùng cặp nội bộ, không còn `exact_original`/`inconsistent_target` ở mọi cặp split và không còn `near_duplicate_original` giữa `train-dev`/`train-test`, **chỉ còn** `near_duplicate_original` giữa `dev-test` (do `dev`/`test` gốc được giữ nguyên; danh sách cảnh báo và count được lưu đầy đủ trong `manifest.json` và `audit_report.json`); không tuyên bố toàn bộ corpus hoàn toàn không có va chạm;
    - `FAIL` (exit `1`): còn bất kỳ va chạm bị cấm nào (`train`/`dev`/`test` internal `exact_pair_duplicates`/`inconsistent_target`, `train-dev`/`train-test` `exact_original`/`near_duplicate_original`, hoặc `dev-test` `exact_original`/`inconsistent_target`);
    - Thiếu split, thừa split hoặc split rỗng là lỗi (exit code `2`), không phải `PASS`.
  - **Lọc `train` tất định (`--filter-l4`)**: giữ nguyên `dev`/`test`; chỉ loại khỏi `train` bản sao `exact_pair_duplicates` (giữ bản đầu) và các hàng `train` có `original` trùng hoặc near-duplicate `>= 0.85` với `original` của `dev`/`test`. Không dùng `normalized` target của `dev`/`test` hay kết quả model để quyết định lọc. Đếm riêng số hàng `train` duy nhất bị loại.
  - **Audit khi chuẩn bị dữ liệu**: `prepare_data.py --audit` kiểm tra toàn bộ split (và từng subset nếu dùng `--subset-sizes`) trước khi ghi file. Nếu `FAIL`, không file nào được ghi và exit code là `1`; file cũ trong thư mục output được giữ nguyên. `--allow-leakage` cho phép ghi nhưng manifest vẫn ghi `FAIL`.
  - **Ngưỡng**: so sánh bằng số hữu tỉ chính xác, nên cặp có độ tương đồng đúng bằng ngưỡng được tính là near-duplicate.
  - **Ghi nhận vào manifest**: cờ `--update-manifest` ghi `audit_policy_version` (`"l4-v1"`), `warnings`, cấu hình near-duplicate, trạng thái audit và số lượng collision trực tiếp vào `manifest.json`. `audit_scope` là `before_subset` (toàn bộ split, từ `prepare_data.py` gốc) hoặc `split_files` (file trên đĩa, từ `audit_data.py` hoặc từng nested subset). Mỗi nested subset trong `subsets/<k>/` có `manifest.json` và `audit_report.json` riêng, không ghi đè report gốc.
  - **Gắn dev/test**: `prepare_data.py` luôn ghi `prepared_split_sha256` cho dev và test, kể cả khi không dùng `--audit`. `--update-manifest` từ chối (exit code `2`, không ghi manifest hay report) nếu dev hoặc test khác bản gốc, dù truyền bằng `--dev`/`--test` hay thay file trên đĩa. Train không bị ràng buộc để có thể audit subset. Manifest cũ phải chạy lại `prepare_data.py`.
  - **Chặn khi huấn luyện**: `train_qlora.py` đọc `manifest.json` cạnh file `--train` (hoặc `--manifest`) và từ chối với exit code `2`, trước khi import thư viện GPU, nếu thiếu manifest hoặc audit, `audit_policy_version != "l4-v1"`, `status` không thuộc `("PASS", "PASS_WITH_WARNINGS")`, `has_leakage` khác `false`, phát hiện va chạm bị cấm trong `internal_collisions`/`cross_split_collisions`, thiếu cảnh báo khi `PASS_WITH_WARNINGS`, file train/dev không khớp `split_sha256`, hash dev/test trong audit khác `prepared_split_sha256`, threshold lớn hơn `0.85`, hoặc cấu hình near-duplicate khác mặc định. Chỉ so hash của test trong manifest, không mở file test. Đường dẫn tuyệt đối của file train/dev không được chứa `*`, `?`, `[`, `]`, `{`, `}` hoặc `::`. Không có cờ bỏ qua.
- Không đưa nội dung dataset có giấy phép hạn chế hoặc dữ liệu cá nhân vào Issue, log, fixture, prompt mẫu hay Pull Request.

## Fixture trong repository

`data/examples.jsonl` là dữ liệu tổng hợp nguyên gốc, chỉ dùng để kiểm thử CLI và metric. File này không phải benchmark dataset và kết quả trên file không được trình bày như kết quả nghiên cứu.

Mọi dữ liệu mới được đề xuất đưa vào repository phải có provenance, license, mục đích sử dụng và xác nhận không chứa thông tin cá nhân hoặc nội dung không được phép công bố.
