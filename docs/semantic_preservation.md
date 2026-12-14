# Đánh giá Semantic Preservation và Over-Normalization (Issue #8)

Tài liệu này quy định phân loại lỗi over-normalization, kiểm tra bảo toàn thành phần và ranh giới giữa kiểm tra tự động với đánh giá con người trong `src/vietnorm_qlora/semantic_preservation.py` (`PRESERVATION_SCHEMA_VERSION = "1.1"`).

## 1. Taxonomy lỗi over-normalization (`TAXONOMY_VERSION = "1.1"`)

| Mã lỗi | Mô tả | Tín hiệu tự động |
|---|---|---|
| `unnecessary_edit_on_clean` | Mô hình sửa câu vốn đã chuẩn (`original == normalized`) | So khớp chuỗi NFC trên `unchanged_subset` |
| `number_changed` | Biến đổi số có dấu (`-5` khác `5`), thập phân, ngày tháng, `%` hoặc tự ý thêm số | Regex số có dấu ngoài URL |
| `url_changed` | Biến đổi, cắt cụt hoặc tự ý thêm URL (`http://`, `https://`, `www.`) | Trích xuất URL (tách riêng dấu câu cuối URL) |
| `emoji_changed` | Mất, đổi hoặc tự ý chèn mới emoji Unicode | Trích xuất codepoint emoji |
| `proper_noun_changed` | Biến đổi hoặc tự ý chèn `@handle`/`#tag`, viết tắt hoa, viết hoa giữa câu | Heuristic viết hoa + `@`/`#` ngoài URL |
| `punctuation_changed` | Đổi hoặc thêm dấu câu (kể cả dấu câu cuối URL như `.` hay `!`) | Trích xuất dấu câu ngoài URL (giữ lại dấu cuối URL) và ngoài token số |

## 2. Mẫu số, phạm vi từng heuristic và thêm thành phần giả

Mỗi thành phần trong `invariant_checks[kind]` báo cáo hai tỷ lệ tách biệt với mẫu số rõ ràng:
- **`preservation_rate`** (`tested_count` làm mẫu số): chỉ tính trên các dòng mà cả `original` và `normalized` đều có cùng danh sách thành phần `kind` khác rỗng.
- **`absent_clean_rate` & `spurious_insertion_count`** (`absent_tested_count` làm mẫu số): kiểm tra các dòng mà cả `original` lẫn `normalized` đều **không** có thành phần `kind`; nếu `prediction` tự ý chèn thêm (ví dụ thêm emoji, số hoặc URL), hệ thống ghi nhận `spurious_insertion_count`, cộng vào `category_violation_counts` và đánh dấu `row_violations`.

## 3. Nguồn fixture public và bảo toàn không rò rỉ dữ liệu

- Fixture `tests/fixtures/semantic_preservation_synthetic.json` hoàn toàn **tổng hợp 100%**, không chứa hàng ViLexNorm hay dữ liệu cá nhân. Không sử dụng tập `ViLexNorm test` để thiết kế hoặc tinh chỉnh heuristic.
- Trong `flagged_records`, `record_id` chỉ cho phép định danh an toàn dạng `[A-Za-z0-9_.-]{1,48}`; mọi chuỗi `id` tự do khác bị thay bằng hàm băm ngắn `hashed-<sha256[:12]>` để ngăn rò rỉ văn bản thô qua trường `id`.

## 4. Tách biệt kiểm tra tự động và tương đương ngữ nghĩa

- `human_evaluation.semantic_equivalence_proven = false` và `required_for_semantic_equivalence = true`.
- Kiểm tra tự động **không** chứng minh được tương đương ngữ nghĩa; đảo cực phủ định, đổi nghĩa từ vựng hoặc biến đổi sắc thái bắt buộc phải đánh giá qua ERR/exact match và rà soát con người (`human_evaluation`).
