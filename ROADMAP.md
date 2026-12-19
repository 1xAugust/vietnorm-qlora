# Lộ trình

File này là nguồn duy nhất cho tiến độ và các hạng mục nghiên cứu dự kiến của dự án.

- [x] Tạo cấu trúc public starter tối giản và README
- [x] Bổ sung identity baseline chạy trên CPU và unit test cho các metric cơ bản
- [x] Bổ sung script chuẩn bị split `train`/`dev`/`test` chính thức (`ngxtnhi/ViLexNorm`), lọc L4 và nested subsets `1k/3k/5k` (chạy trên CPU, `8.351` mẫu train sau lọc)
- [x] Xác minh QLoRA training end-to-end trên Colab T4 và cố định dependency versions (smoke #13 CLOSED: run `t4-smoke-20261214T153128Z-df9c2a`, commit `18fb2ce`)
- [x] Khóa benchmark protocol `v1-l4` và chạy tái lập Identity + Untuned Qwen baseline trên Dev/Test (Issues #11 & #12 CLOSED; run `14b1df`, `ERR=-1.413894` trên Test)
- [x] Training LoRA adapters với các nested subset `1k/3k/5k` trên Colab T4 (Issue #14 CLOSED: PR #41 `834d5f9`, runs `66d739`, `0fa8f3`, `a948a1`)
- [x] Triển khai ERR token-aligned theo đặc tả dự án kèm test (Spec v2, chưa chứng minh tương thích bài báo)
- [x] Xây dựng semantic-preservation test set tổng hợp và kiểm tra bảo toàn trên Dev/Test (Issue #8 CLOSED)
- [x] Đánh giá kiểm soát cả 3 adapter `1k/3k/5k` trên Dev/Test, tái tính CPU 6/6 và phân tích error buckets (Issue #15 CLOSED: PR #42 `e61238e`, QLoRA 5k `EM=0.589474`, `ERR=0.688020`)
- [x] Chuẩn hóa Ruff format, unit test CLI, notebook tái lập, model card, CITATION.cff và kết quả nghiên cứu (Issues #1, #2, #17, #18 — chưa tạo tag release trước khi maintainer duyệt)
- [x] Nghiệm thu báo cáo cuối (#16) và ứng dụng demo Gradio an toàn trên Colab T4 (#19)
- [x] Phát hành tagged release `v0.1.0` (chỉ mã nguồn MIT, notebook và tài liệu kỹ thuật; chưa phát hành công khai trọng số adapter) sau phê duyệt bằng văn bản của maintainer (#18)

- [ ] Phát hành v0.1.1: adapter-only release assets đã xác minh, Colab tự tải và kiểm tra thực tế trên T4. Giữ nguyên kết quả v1-l4 và lịch sử v0.1.0.
