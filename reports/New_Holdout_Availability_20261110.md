# Kiểm tra dữ liệu holdout mới tại máy

Ngày10/11/2026. Chỉ đọc Writer_ID và tên file trong split lists; không đọc nhãn hay dự đoán test.

Writer lịch sử đã biết: 201; tổng writer bị loại thận trọng: 201.

| Nguồn | File | Writer | Writer có thể mới |
|---|---:|---:|---:|
| line | 255 | 201 | 0 |
| word | 255 | 201 | 0 |
| paragraph | 255 | 201 | 0 |

**Chưa tìm thấy nguồn Line có writer mới đủ điều kiện sơ bộ trong dữ liệu hiện có.**
Ảnh khác cùng writer cũ, hoặc chia lại train/validation/test đã dùng, không tạo independent holdout mới.
Không dùng Word/Paragraph thay cho Line mà không có thiết kế và nhãn phù hợp.

Chi tiết metadata: `runs/new_holdout_metadata_20261110/availability.json`.
