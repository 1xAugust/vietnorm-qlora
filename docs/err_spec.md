# Đặc tả Error Reduction Rate (ERR) cho VietNorm-QLoRA

Phiên bản đặc tả: 2. Issue #6. Maintainer đã phê duyệt sáu quy ước (một số có sửa) ngày 2026-12-03.

Tài liệu này là hợp đồng cho Issue #7. Cách tính tham chiếu nằm ở `tests/err_reference.py` (chỉ dùng cho test, không phải module production); test vectors nằm ở `tests/fixtures/err_test_vectors.json`.

> **Không gắn nhãn `paper-compatible`.** Tên phải dùng khi báo cáo: *"ERR theo công thức ViLexNorm, token Levenshtein theo quy ước dự án"*. Tác giả ViLexNorm không công bố evaluator, nên chưa thể chứng minh hai cách tính cho cùng kết quả.

## 1. Nguồn và phạm vi bằng chứng

| Nguồn | Thư mục |
|:--|:--|
| ViLexNorm | Thanh-Nhi Nguyen, Thanh-Phong Le, Kiet Van Nguyen. 2024. *ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text*. EACL 2024 (Volume 1: Long Papers), tr. 1421–1437. [2024.eacl-long.85](https://aclanthology.org/2024.eacl-long.85/), DOI [10.18653/v1/2024.eacl-long.85](https://doi.org/10.18653/v1/2024.eacl-long.85). Metadata ACL Anthology ghi tác giả thứ ba là "Kiet Nguyen"; PDF ghi "Kiet Van Nguyen". |
| MoNoise | Rob van der Goot. 2019. *MoNoise: A Multi-lingual and Easy-to-use Lexical Normalization Tool*. ACL 2019 System Demonstrations, tr. 201–206. [P19-3032](https://aclanthology.org/P19-3032/), DOI [10.18653/v1/P19-3032](https://doi.org/10.18653/v1/P19-3032). |
| MultiLexNorm | Rob van der Goot và 12 đồng tác giả. 2021. *MultiLexNorm: A Shared Task on Multilingual Lexical Normalization*. W-NUT 2021, tr. 493–509. [2021.wnut-1.55](https://aclanthology.org/2021.wnut-1.55/), DOI [10.18653/v1/2021.wnut-1.55](https://doi.org/10.18653/v1/2021.wnut-1.55). |
| Evaluator MultiLexNorm | [`scripts/normEval.py`](https://bitbucket.org/robvanderg/multilexnorm/src/master/scripts/normEval.py), đọc ngày 2026-12-03 trên nhánh `master` (chưa pin commit). |

Các phát biểu dưới đây là diễn giải, không phải trích nguyên văn.

| Khía cạnh | Nguồn xác nhận | Nguồn không công bố → quy ước dự án |
|:--|:--|:--|
| Công thức ERR | ViLexNorm mục 4.3, công thức (1), tr. 1426; MoNoise mục 4.1, công thức (1), tr. 203: `(Acc_system − Acc_baseline) / (1 − Acc_baseline)` | Định nghĩa accuracy khi độ dài chuỗi thay đổi → Quy ước 2 |
| Baseline | ViLexNorm, MoNoise, MultiLexNorm: LAI giữ nguyên đầu vào và có ERR = 0 | Corpus không có lỗi nào → Quy ước 5 |
| ERR âm | Cả ba nguồn cho phép; ViLexNorm Bảng 3 (tr. 1427) có giá trị −4,3781 | Chặn dưới → không chặn |
| 1-n, n-1 | ViLexNorm mục 4.3 nêu dùng khoảng cách Levenshtein để tính accuracy ở cấp token trong các phép biến đổi này | Chi phí, alignment, mẫu số → Quy ước 2, 3 |
| Tokenization | ViLexNorm mục 4.2 thử cả dữ liệu tách từ bằng VnCoreNLP và không tách từ | Unicode, hoa/thường, dấu câu → Quy ước 1 |
| Precision/Recall | ViLexNorm báo cáo hai chỉ số nhưng không đưa công thức. MoNoise (chú thích Bảng 2, chú thích chân trang 6) nêu từ bị chuẩn hóa thành ứng viên sai chỉ tính là FP, đồng thời ghi W-NUT tính cả FP và FN | Toàn bộ định nghĩa → Quy ước 3, 4 |
| Cấp tổng hợp | `normEval.py` gộp số token toàn corpus rồi tính ERR một lần. ViLexNorm không nêu | Quy ước 6 |
| Câu sạch | ViLexNorm mục 3.2 loại câu không có từ cần chuẩn hóa | Dữ liệu khác → Quy ước 5 |

`normEval.py` yêu cầu ba chuỗi đã căn sẵn cùng độ dài, so khớp từng vị trí, mặc định phân biệt hoa/thường (có tùy chọn hạ chữ thường), không tính Precision/Recall và không xử lý mẫu số bằng 0. Dự án sinh văn bản tự do nên không dùng trực tiếp được evaluator này. Repository công khai của ViLexNorm (`ngxtnhi/ViLexNorm`, commit `1070c6b`) chỉ gồm README và dữ liệu, không có evaluator.

## 2. Quy ước 1 — Tokenizer của metric

```python
tokens = unicodedata.normalize("NFC", text).split()
```

- NFC hợp nhất ký tự dựng sẵn và ký tự tổ hợp (NFD). **Không** dùng NFKC: `x²`, `①`, `½` giữ nguyên, nên việc model đổi `x²` thành `x2` bị tính là lỗi.
- Tách theo whitespace Unicode của `str.split()`; phân biệt hoa/thường; dấu câu thuộc về token chứa nó.
- Không quy đổi vị trí dấu thanh: `hòa` và `hoà` là hai token khác nhau. Đây là giới hạn đã biết, có thể phạt biến thể chính tả hợp lệ.
- Tokenizer này **độc lập với tokenizer của Qwen** (subword). Không dùng subword của Qwen để tính metric.
- Input không phải `str` gây `ValueError`.

## 3. Quy ước 2 — Token edit distance, TER và ERR

`D(A, B)` là khoảng cách Levenshtein trên token, chi phí substitution = insertion = deletion = 1. Với corpus gồm các bộ `(S_i, G_i, P_i)`:

$$D_b = \sum_i D(S_i, G_i), \quad D_s = \sum_i D(P_i, G_i), \quad N = \sum_i |G_i|$$

$$\text{TER}_b = D_b / N, \quad \text{TER}_s = D_s / N, \qquad \boxed{\text{ERR} = \frac{D_b - D_s}{D_b}}$$

- TER là tỷ lệ lỗi thô và **có thể lớn hơn 1**.
- `bounded_accuracy = max(0, 1 − TER)` chỉ là chỉ số phụ. Nó bị **chặn vào [0, 1]** nên phải luôn mang tiền tố `bounded_` và **không** được dùng để tính ERR.
- Miền giá trị: ERR ∈ (−∞, 1]. Bằng 1 khi và chỉ khi `D_s = 0`; bằng 0 khi `D_s = D_b` (LAI luôn vậy); âm khi `D_s > D_b`. Không chặn dưới: V14 và V15 có cùng bounded accuracy 0 nhưng ERR −5 và −11.

**Liên hệ với công thức paper.** Đặt accuracy thô `A = 1 − D/N` với `N > 0`, `D_b > 0`:

$$\frac{A_s - A_b}{1 - A_b} = \frac{(1 - D_s/N) - (1 - D_b/N)}{D_b/N} = \frac{D_b - D_s}{D_b}$$

Hai công thức đồng nhất **với định nghĩa accuracy thô này**; `N` triệt tiêu. Đẳng thức không còn đúng nếu accuracy bị chặn về 0, hoặc accuracy được đếm theo vị trí như `normEval.py`. Với chuỗi cùng độ dài, `D` nhỏ hơn hoặc bằng số vị trí khác nhau, và có thể nhỏ hơn thật sự. Không biết ViLexNorm đã dùng định nghĩa nào.

## 4. Quy ước 3 — Correction events

### 4.1 Định nghĩa

Mỗi thao tác token khác match trong một alignment **có chi phí tối thiểu** từ `S` là **một** event. Không gộp các thao tác liền kề.

| Event | Ý nghĩa |
|:--|:--|
| `("sub", i, i+1, t)` | thay token `S[i]` bằng `t` (`t ≠ S[i]`) |
| `("del", i, i+1, null)` | xóa `S[i]` |
| `("ins", i, i, t)` | chèn `t` ngay trước `S[i]` (hoặc cuối câu khi `i = |S|`); thứ tự các lần chèn tại cùng khe được giữ |

Mọi alignment tối ưu có đúng `D` event. Vì vậy số target event luôn là `D(S, G)` và số predicted event luôn là `D(S, P)`, không phụ thuộc tie-break.

### 4.2 TP, FP, FN

Alignment tối ưu thường không duy nhất (token lặp, 1-n, n-1, mixed). Chọn cố định một alignment cho mỗi phía có thể làm mất điểm của token đã sửa đúng. Do đó:

- **TP** = độ dài dãy con chung dài nhất của hai dãy event, lấy **lớn nhất trên mọi cặp** alignment tối ưu `(S→G, S→P)`.
- **FP** = `D(S, P) − TP`; **FN** = `D(S, G) − TP`.

Một token cần sửa nhưng sửa sai tạo một FP và một FN (gần cách W-NUT hơn cách MoNoise). Không định nghĩa TN.

### 4.3 Thuật toán tất định

Quy hoạch động trên trạng thái `(i, j, k)` là vị trí trong `S, G, P`, từ `(0,0,0)`. Một cạnh chỉ hợp lệ nếu nằm trên một alignment tối ưu (chi phí tiến + cạnh + chi phí lùi = D). Trong các đường có TP lớn nhất, chọn bước hợp lệ đầu tiên theo thứ tự:

1. Dùng `S[i]`: cả hai phía đi chéo (TP nếu cùng thay bằng một token khác `S[i]`);
2. `G` đi chéo, `P` xóa;
3. `G` xóa, `P` đi chéo;
4. cả hai xóa (TP);
5. cả hai chèn cùng token (TP);
6. chỉ `G` chèn;
7. chỉ `P` chèn.

Giá trị TP không phụ thuộc thứ tự này; thứ tự chỉ cố định danh sách `matched_events`.

Bất biến được test: `0 ≤ TP ≤ min(D(S,G), D(S,P))`; `P = G ⇒ FP = FN = 0`; `P = S ⇒ TP = 0`; hoán đổi `G` và `P` giữ nguyên TP; `D(P, G) ≤ FP + FN`. TP còn được so với oracle liệt kê toàn bộ alignment.

### 4.4 Giới hạn

- TP là mức khớp **tối đa** trong các alignment tối ưu, nên có thể lạc quan khi token lặp. Nó không chọn được alignment đúng về ngữ nghĩa nếu alignment đó không có chi phí tối thiểu.
- Một phép 1-n hoặc n-1 tạo nhiều event, nên có trọng số lớn hơn phép 1-1. Điểm từng phần ở đây (V12, V28) chỉ phản ánh thao tác token trùng nhau, **không** chứng minh phần đó đúng về nghĩa; V28 còn được tính một phép xóa dù từ chưa gộp đúng. Cần phân tích thủ công cho kết luận về nghĩa.
- Không đo tương đương ngữ nghĩa, không cho điểm một phần ở cấp ký tự.

### 4.5 Tên chỉ số

`correction_event_precision = TP/(TP+FP)`, `correction_event_recall = TP/(TP+FN)`. Không gọi tắt là Precision/Recall của ViLexNorm và **không so sánh trực tiếp với Bảng 3** của paper, vì chưa chứng minh hai định nghĩa tương đương. Hai chỉ số này không tham gia tính ERR.

## 5. Quy ước 4 và 5 — Mẫu số bằng 0, dữ liệu rỗng

| Điều kiện | Giá trị | Status |
|:--|:--|:--|
| `TP + FP = 0` | `correction_event_precision = null` | `undefined_no_predictions` |
| `TP + FN = 0` | `correction_event_recall = null` | `undefined_no_targets` |
| `D_b = 0`, `D_s = 0` | `err = null` | `zero_denominator_clean` |
| `D_b = 0`, `D_s > 0` | `err = null` | `zero_denominator_degraded` |
| `N = 0` | `ter_*`, `bounded_accuracy_* = null` | `undefined_no_gold_tokens` |
| Không có câu sạch | `clean_preservation_rate = null` | `undefined_no_clean_sentences` |
| Corpus rỗng | `ValueError` | – |
| Còn lại | số thực | `defined` |

- `correction_event_status` là `computed`, `not_requested` hoặc `resource_limit_exceeded`; xem mục 5.1.
- Không thay `null` bằng 0 khi tính toán, lưu hoặc vẽ biểu đồ.
- Gold rỗng (0 token) hợp lệ: vẫn đóng góp vào `D_b`, `D_s` và event; ERR vẫn xác định nếu `D_b > 0`.
- **Câu sạch** là câu có `D(S, G) = 0`. `clean_preservation_rate` = số câu sạch có `D(P, G) = 0` / số câu sạch. Chỉ số này và `token_exact_matches` (số câu có `D(P, G) = 0`) phân biệt hai tình huống mẫu số 0. `token_exact_matches` so sánh sau tokenizer metric nên **khác** `exact_match` so chuỗi thô hiện có.

### 5.1 Giới hạn tài nguyên và chế độ chỉ tính ERR

Bổ sung theo review PR #23; không đổi sáu quy ước và không đổi giá trị của vector nào.

- ERR, TER, bounded accuracy, số câu khớp và câu sạch **luôn** được tính trên mọi record, độc lập với correction events.
- Khớp correction events có hai giới hạn cho mỗi câu: `max_table_cells` (tổng số ô bốn bảng khoảng cách, `2(|S|+1)(|G|+|P|+2)`, kiểm tra trước khi cấp phát) và `max_states` (số trạng thái `(i, j, k)`, kiểm tra trước khi chạy DP).
- Khi có ít nhất một record vượt giới hạn: `tp`, `fp`, `fn`, precision và recall của **cả corpus** là `null` với status `resource_limit_exceeded`; `correction_event_over_limit` liệt kê mọi record vượt. Chế độ `error` ném `MatchLimitError`. Không bỏ record, không cắt token, không tính micro-average trên phần còn lại.
- Chế độ chỉ tính ERR trả `null` với status `not_requested`. Các status này thay cho status ở bảng trên.
- Trường hợp `S = G`, `S = P`, `G = P` có TP đã biết nên không cần DP và không chịu giới hạn. Khi số trạng thái lớn hơn số ô bảng và hai phía không có event chung nào, TP = 0 và cũng không cần DP.

## 6. Quy ước 6 — Micro-average

Gộp `D_b`, `D_s`, `N`, `TP`, `FP`, `FN` trên toàn corpus rồi tính mỗi tỷ số **một lần**. Không lấy trung bình ERR từng câu làm ERR chính thức. Câu sạch không bị loại: lỗi model gây ra trên câu sạch vẫn cộng vào `D_s` (C02). Trên corpus có câu sạch, giá trị không so trực tiếp được với corpus đã lọc câu sạch.

Số thực lưu ở độ chính xác đầy đủ, chỉ làm tròn khi trình bày; fixture làm tròn 6 chữ số.

## 7. Test vectors tổng hợp

Toàn bộ dữ liệu là tổng hợp, không chứa hàng ViLexNorm, và không phải benchmark. Văn bản từng vector nằm trong file JSON. Test kiểm tra bảng này khớp JSON. `P sự kiện`/`R sự kiện` là `correction_event_precision`/`correction_event_recall`.

Ví dụ tính tay V10: `mik ko bt` → gold `mình không biết`, dự đoán `mình không bt`. `D_b = 3`, `D_s = 1`, ERR = 2/3. Target có 3 sub, predicted có 2 sub trùng hai sub đầu ⇒ TP/FP/FN = 2/0/1.

Ví dụ V13: `ko hnay` → gold `không hôm nay`, dự đoán `không hnay`. `S→G` có nhiều alignment chi phí 3; alignment chứa `sub(0, không)` khớp event duy nhất của dự đoán ⇒ 1/0/2.

Ví dụ C02: V04 (`D_b=2, D_s=0`) và V09 (`D_b=0, D_s=2`) ⇒ ERR = (2−2)/2 = 0, dù V04 riêng lẻ đạt 1.

| ID | D_b | D_s | N | ERR | TP/FP/FN | P sự kiện | R sự kiện |
|:--|--:|--:|--:|--:|:-:|--:|--:|
| `V01_lai` | 3 | 3 | 5 | 0 | 0/0/3 | null | 0 |
| `V02_positive` | 3 | 1 | 5 | 0.666667 | 2/0/1 | 1 | 0.666667 |
| `V03_negative` | 3 | 5 | 5 | -0.666667 | 0/2/3 | 0 | 0 |
| `V04_one_to_n` | 2 | 0 | 5 | 1 | 2/0/0 | 1 | 1 |
| `V05_n_to_one` | 2 | 0 | 4 | 1 | 2/0/0 | 1 | 1 |
| `V06_wrong_insertion` | 1 | 2 | 5 | -1 | 0/2/1 | 0 | 0 |
| `V07_clean_kept` | 0 | 0 | 6 | null | 0/0/0 | null | null |
| `V08_clean_kept_short` | 0 | 0 | 4 | null | 0/0/0 | null | null |
| `V09_clean_degraded` | 0 | 2 | 4 | null | 0/2/0 | 0 | null |
| `V10_adjacent_partial` | 3 | 1 | 3 | 0.666667 | 2/0/1 | 1 | 0.666667 |
| `V11_adjacent_one_wrong` | 3 | 1 | 3 | 0.666667 | 2/1/1 | 0.666667 | 0.666667 |
| `V12_one_to_n_partial` | 2 | 1 | 3 | 0.5 | 1/0/1 | 1 | 0.5 |
| `V13_mixed_ambiguous` | 3 | 2 | 3 | 0.333333 | 1/0/2 | 1 | 0.333333 |
| `V14_overgeneration_6` | 1 | 6 | 2 | -5 | 0/6/1 | 0 | 0 |
| `V15_overgeneration_12` | 1 | 12 | 2 | -11 | 0/12/1 | 0 | 0 |
| `V16_repeated_full` | 1 | 0 | 2 | 1 | 1/0/0 | 1 | 1 |
| `V17_repeated_partial` | 2 | 1 | 2 | 0.5 | 1/0/1 | 1 | 0.5 |
| `V18_nfd_equals_nfc` | 0 | 0 | 2 | null | 0/0/0 | null | null |
| `V19_compatibility` | 0 | 1 | 3 | null | 0/1/0 | 0 | null |
| `V20_tone_placement` | 0 | 1 | 2 | null | 0/1/0 | 0 | null |
| `V21_case_sensitive` | 2 | 1 | 2 | 0.5 | 1/0/1 | 1 | 0.5 |
| `V22_punctuation` | 2 | 1 | 3 | 0.5 | 1/0/1 | 1 | 0.5 |
| `V23_gold_empty_kept` | 1 | 0 | 0 | 1 | 1/0/0 | 1 | 1 |
| `V24_gold_empty_missed` | 1 | 1 | 0 | 0 | 0/0/1 | null | 0 |
| `V25_all_empty` | 0 | 0 | 0 | null | 0/0/0 | null | null |
| `V26_prediction_empty` | 1 | 2 | 2 | -1 | 0/2/1 | 0 | 0 |
| `V27_delete_and_insert` | 1 | 1 | 2 | 0 | 1/1/0 | 0.5 | 1 |
| `V28_n_to_one_partial` | 2 | 1 | 4 | 0.5 | 1/0/1 | 1 | 0.5 |

| ID | D_b | D_s | N | ERR | TP/FP/FN | P sự kiện | R sự kiện |
|:--|--:|--:|--:|--:|:-:|--:|--:|
| `C01_mixed_lengths` | 9 | 4 | 18 | 0.555556 | 6/2/3 | 0.75 | 0.666667 |
| `C02_clean_degraded_counts` | 2 | 2 | 9 | 0 | 2/2/0 | 0.5 | 1 |
| `C03_all_clean_kept` | 0 | 0 | 10 | null | 0/0/0 | null | null |
| `C04_all_clean_one_degraded` | 0 | 2 | 10 | null | 0/2/0 | 0 | null |
| `C05_overgeneration_not_clipped` | 3 | 12 | 7 | -3 | 2/12/1 | 0.142857 | 0.666667 |
| `C06_lai` | 4 | 4 | 11 | 0 | 0/0/4 | null | 0 |
| `C07_empty_gold_mixed` | 5 | 2 | 5 | 0.6 | 3/0/2 | 1 | 0.6 |

## 8. Yêu cầu cho Issue #7

1. Mọi vector và corpus vector phải khớp `expected` và `matched_events`.
2. Output phải có đủ count thô (`d_*`, `gold_tokens`, `tp/fp/fn`), các status và tên đầy đủ của chỉ số.
3. Giữ nguyên exact match, CER, change rate hiện có.
4. Không import từ `tests/`. Oracle trong test phải độc lập với implementation production. Dùng quy hoạch động lặp: bản tham chiếu dùng đệ quy nên có thể vượt giới hạn đệ quy với câu vài trăm token.

## 9. Trạng thái phê duyệt của maintainer (2026-12-03)

- [x] **Quy ước 1** — duyệt có sửa: NFC, whitespace, phân biệt hoa/thường.
- [x] **Quy ước 2** — duyệt có sửa: TER thô, ERR theo mức giảm edit distance, không clipping.
- [x] **Quy ước 3** — bác cách gộp event liền kề; yêu cầu event theo từng token và alignment tất định. Thuật toán cụ thể ở mục 4.2–4.3 được maintainer chấp nhận ngày 2026-12-03.
- [x] **Quy ước 4** — duyệt.
- [x] **Quy ước 5** — duyệt có sửa: `null` ở cả hai trường hợp.
- [x] **Quy ước 6** — duyệt.

Việc phê duyệt quy ước không đồng nghĩa với xác nhận tương thích paper.
