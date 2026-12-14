# Đánh giá Semantic Preservation và Over-Normalization (Issue #8)

Tài liệu này quy định phân loại lỗi over-normalization, kiểm tra bảo toàn thành phần và ranh giới giữa kiểm tra tự động với đánh giá con người trong `src/vietnorm_qlora/semantic_preservation.py`.

## 1. Taxonomy lỗi over-normalization (`TAXONOMY_VERSION = "1"`)

| Mã lỗi | Mô tả | Tín hiệu tự động |
|---|---|---|
| `unnecessary_edit_on_clean` | Mô hình sửa câu vốn đã chuẩn (`original == normalized`) | So khớp chuỗi NFC trên tập `unchanged_subset` |
| `number_changed` | Biến đổi số nguyên, số thập phân, ngày tháng hoặc phần trăm | Trích xuất regex có thứ tự ngoài URL |
| `url_changed` | Biến đổi, cắt cụt hoặc sai lệch URL (`http://`, `https://`, `www.`) | Trích xuất URL theo thứ tự |
| `emoji_changed` | Mất, đổi hoặc thêm mới biểu tượng cảm xúc Unicode | Trích xuất codepoint emoji theo thứ tự |
| `proper_noun_changed` | Biến đổi tên riêng viết hoa giữa câu, từ viết tắt hoa (`HaUI`, `AI`) hoặc `@handle`/`#tag` | Heuristic viết hoa + `@`/`#` ngoài URL |
| `punctuation_changed` | Thay đổi dấu câu cấu trúc hoặc cuối câu (`!`, `?`, `.`, `,`, `()`, `-`) | Trích xuất dấu câu ngoài URL và token số |

## 2. Nguồn fixture public và quy tắc dữ liệu

- Fixture `tests/fixtures/semantic_preservation_synthetic.json` hoàn toàn **tổng hợp 100%** do nhóm tự tạo cho kiểm thử đơn vị và kiểm chứng bảo toàn thành phần.
- **Không** chứa bất kỳ mẫu nào từ `ViLexNorm` hay dữ liệu cá nhân/người dùng thật.
- Báo cáo JSON sinh từ `evaluate_preservation` **chỉ lưu ID/chỉ số dòng và danh sách mã lỗi**, không lặp lại nội dung văn bản gốc hoặc dự đoán để có thể chia sẻ an toàn ngay cả khi chạy trên split dữ liệu thật.

## 3. Tách biệt kiểm tra tự động và đánh giá con người

Báo cáo luôn tách hai phần độc lập:
- `automatic_checks`: các chỉ số tất định trên tập `unchanged_subset` (`exact_match_rate`, `over_normalization_rate`) và `invariant_checks` cho `numbers`, `urls`, `emojis`, `proper_nouns`, `punctuation`.
- `human_evaluation`: giữ trạng thái `pending_human_review`, `required_for_semantic_equivalence: true` và khung rubric (`meaning_preserved`, `false_positive_severity`, `polarity_or_negation_drift`, `reviewer_notes`).

## 4. Giới hạn đã biết

1. Kiểm tra tự động chỉ phát hiện biến đổi bề mặt; **không** được diễn giải thành chứng minh tương đương ngữ nghĩa tuyệt đối.
2. Heuristic tên riêng dựa vào chữ hoa (khi câu không viết hoa toàn bộ) và `@`/`#`, nên có thể bỏ sót tên riêng viết thường toàn bộ hoặc viết sai hoa ở đầu câu.
3. Các lỗi đảo nghĩa hoặc thay từ sai ngữ cảnh nhưng không chạm tới số/URL/emoji/tên riêng (ví dụ: `"không biết"` thành `"không phải"`) bắt buộc phải được phát hiện qua ERR/exact match và rà soát thủ công trong bước phân tích lỗi (`#15`).
