# Checklist Phát hành `v0.1.0` (Đã được Maintainer Phê duyệt — Issue #18)

Tài liệu này ghi nhận toàn bộ điều kiện cho bản phát hành mã nguồn `v0.1.0` (**giấy phép MIT**). Maintainer đã phê duyệt bằng văn bản ngày `2026-12-15` với phạm vi: **phát hành mã nguồn, notebook, hướng dẫn sử dụng, tài liệu kỹ thuật và kết quả thực nghiệm tổng hợp**; **không phát hành trọng số adapter (`.safetensors`), checkpoint, dữ liệu ViLexNorm thô, raw predictions, báo cáo Word hoặc thông tin cá nhân**.

- [x] Đồng bộ phiên bản `0.1.0` trên `pyproject.toml`, `src/vietnorm_qlora/__init__.py` và `CITATION.cff`
- [x] Xác nhận thông tin tác giả (`VietNorm-QLoRA Contributors`, không chứa thông tin cá nhân), loại bỏ `TODO` khỏi `CITATION.cff` và xác minh URL `https://github.com/1xAugust/vietnorm-qlora`
- [x] Khóa tài liệu `MODEL_CARD.md`, `DATA.md`, `README.md`, `ROADMAP.md`, `docs/results_summary.md`, `docs/dependency_inventory.md`, `docs/gradio_demo.md` và `docs/RELEASE_NOTES_v0.1.0.md`
- [x] Ghi nhận quyết định **chưa phân phối công khai trọng số adapter** do cần rà soát riêng quyền sử dụng và phân phối; tách bạch MIT (mã nguồn) / Apache-2.0 (base model) / CC BY-NC-SA 4.0 (ViLexNorm)
- [x] Xác nhận repository và gói phát hành không chứa `.safetensors`, checkpoint, raw predictions, dữ liệu ViLexNorm thô, file `.docx` hoặc thông tin cá nhân
- [x] Review & merge Pull Request cho các Issues #1, #2, #17, #18 và #19; kiểm tra CFF, TOML, liên kết tài liệu, cài đặt package, CLI smoke test và GitHub Actions CI
- [x] Kiểm tra cuối và phê duyệt bằng văn bản của maintainer ngày `2026-12-15` trước khi gắn Git tag `v0.1.0` / phát hành GitHub Release (kèm ghi nhận đầy đủ giới hạn kiểm thử, không tuyên bố đã tái lập toàn bộ quá trình huấn luyện)
