"""brandeye: phát hiện logo hãng xe trên brand-eye-dataset.

Các module:
    - `paths`: đường dẫn chuẩn của repo (data/, runs/, reports/).
    - `dataset`: đọc nhãn YOLO, kiểm lỗi nhãn, bảng thống kê box/ảnh.
    - `dedup`: tìm ảnh trùng (pHash) giữa các split để chặn rò rỉ train -> val/test.
    - `experiments`: đọc cấu hình thí nghiệm theo chuỗi `parent` (mỗi bước đổi một thứ).
    - `viz`: vẽ box lên ảnh.
"""
