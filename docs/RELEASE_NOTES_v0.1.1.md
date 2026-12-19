# VietNorm-QLoRA v0.1.1 — Bản bàn giao demo

- Mở notebook Colab, chọn GPU T4 và Run all để tự tải Qwen gốc cùng ba adapter đã nghiệm thu (1k/3k/5k); không huấn luyện lại.
- Release assets: adapter_1000.zip, adapter_3000.zip, adapter_5000.zip; mỗi ZIP chỉ chứa adapter_config.json và adapter_model.safetensors. Cả hai file được xác minh theo registry đã khóa trước benchmark. Không có dataset thô, raw predictions, checkpoint trung gian hoặc báo cáo cá nhân.
- Mã nguồn MIT; Qwen gốc Apache-2.0; ViLexNorm CC BY-NC-SA 4.0. Maintainer xác nhận quyền công khai ba adapter ngày 2026-12-19 cho kiểm tra học thuật phi thương mại; không mặc định cấp adapter theo MIT, không cấp quyền thương mại. Xem DATA.md và MODEL_CARD.md.
- Không thay đổi model revision, hyperparameters, inference contract, split, checkpoint đã chọn hoặc số liệu thực nghiệm. Hạn chế một seed và ERR nội bộ vẫn giữ nguyên.
- Bản v0.1.0 chỉ phát hành mã nguồn, giữ nguyên. Notebook có chế độ manual/base_only riêng; không fallback âm thầm. Giữ ALLOW_PUBLIC_SHARE=False mặc định.

## Kiểm tra phát hành

Chỉ công bố Release sau khi CI pass, đủ ba asset được xác minh và có thể tải. Việc kiểm tra CPU không đồng nghĩa đã chạy lại suy luận thật trên T4.
