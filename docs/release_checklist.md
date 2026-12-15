# Checklist Phát hành (Chờ Maintainer Phê duyệt — Issue #18)

Tài liệu này khóa điều kiện trước khi tạo Git tag hoặc release công khai đầu tiên (`v0.1.0`). **Không tạo tag hoặc release khi chưa có phê duyệt rõ ràng của maintainer.**

- [x] Đồng bộ phiên bản `0.1.0` trên `pyproject.toml`, `src/vietnorm_qlora/__init__.py` và `CITATION.cff`
- [x] Loại bỏ comment `TODO` khỏi `CITATION.cff` và xác minh URL repository `https://github.com/1xAugust/vietnorm-qlora`
- [x] Khóa tài liệu `MODEL_CARD.md`, `DATA.md`, `README.md`, `ROADMAP.md` và `docs/results_summary.md` phản ánh đúng số liệu thực nghiệm và giới hạn
- [x] Xác nhận bằng văn bản quyết định giấy phép phân phối adapter (CC BY-NC-SA 4.0 theo `ngxtnhi/ViLexNorm`, không gộp vào giấy phép MIT của mã nguồn)
- [x] Xác nhận repository không chứa `.safetensors`, checkpoint, raw predictions hoặc dữ liệu ViLexNorm thô
- [ ] Review & merge Pull Request cho các Issues #1, #2, #17, #18 và #19
- [ ] Kiểm tra cuối và phê duyệt bằng văn bản của maintainer trước khi gắn Git tag / phát hành Release
