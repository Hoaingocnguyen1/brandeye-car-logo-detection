# Logo nhỏ: hiện trạng và các hướng có thể thử

Ghi chú cho nhóm (2026-12-30), viết sau khi đã chốt mô hình e11 (YOLO11s + mixup 0.3). Logo nhỏ
là điểm yếu lớn nhất còn lại. Mỗi hướng dưới đây có bằng chứng từ dữ liệu của mình, cách chạy trong
repo, chi phí và cách đo. Chưa hướng nào được chạy.

"Logo nhỏ" theo chuẩn COCO: cạnh box (căn bậc hai diện tích) < 32 px trên ảnh 640
(`src/brandeye/dataset.py`). Số liệu dưới đây lấy từ `reports/analysis/e11*_{val,test}/gt.csv`,
trung bình 3 seed của e11, ngưỡng tin cậy 0.25.

## 1. Hiện trạng

| | Valid | Test |
|---|---:|---:|
| Tỉ lệ box là logo nhỏ | 39% | 50% |
| Logo nhỏ tìm đúng | 76% | 68% |
| Logo vừa tìm đúng (so sánh) | 92% | 88% |
| Phần trong tổng số box bị bỏ sót là logo nhỏ | 57% | **70%** |
| Logo nhỏ tìm đúng, theo cạnh: ≤ 16 / 16–24 / 24–32 px | 0% / 65% / 86% | 24% / 62% / 78% |
| Logo nhỏ đúng có khung chặt (IoU ≥ 0.75) | 57% | 53% |
| Logo lớn đúng có khung chặt (so sánh) | 95% | 97% |

Đọc bảng:
- **Bỏ sót, không phải ngưỡng.** Logo nhỏ bị sót có cạnh trung vị ~22 px. Chỉ 19% trong số đó có
  bất kỳ dự đoán nào ≥ 0.1 ở đúng chỗ, nên hạ ngưỡng `conf` gần như không cứu được: mô hình
  không "thấy" logo.
- **Khung lỏng làm tụt mAP50-95.** Logo nhỏ tìm đúng thì chỉ ~55% khớp chặt, so với ~95% ở logo
  lớn. mAP50-95 tính trung bình ở IoU 0.5 → 0.95 nên phần này bị phạt nặng.
- **Có thể có trần do nhãn.** Ngay trên tập train (e01), chỉ 85% box logo nhỏ đạt IoU ≥ 0.75: lệch
  vài pixel ở box 20 px đã mất 0.2 IoU, và nhãn tay ở cỡ này khó chính xác.
- Test khó hơn valid chủ yếu vì có nhiều logo nhỏ hơn (50% so với 39%).

## 2. Đã thử, không giúp logo nhỏ

| Thí nghiệm | Logo nhỏ tìm đúng | Vì sao không giúp |
|---|---:|---|
| `e05_imgsz_960` (train ảnh 960, YOLO11n) | 67% (mốc 68–74%) | n thiếu sức chứa; chậm 1,8×. **Chưa thử trên s + mixup** |
| Suy luận ở 960 với mô hình train ở 640 | mAP 0.445 (640: 0.490) | Lệch tỉ lệ giữa lúc train và lúc dự đoán |
| `e06d_scale_zoom` (phóng to nhiều hơn) | 62% | Augment lệch về phóng to, ít ví dụ logo nhỏ |
| `e08_freeze10` (đóng băng backbone) | 50% | Đặc trưng COCO đóng băng không hợp logo nhỏ |
| `e09_yolo11m` | 76% (s: 77%) | Thêm sức chứa không giúp ở mức này |

Có giúp: n → s (70% → 77%) và mixup trên s (giữ ~76–79%, tăng chủ yếu ở logo vừa).

## 3. Các hướng có thể thử

Xếp từ rẻ đến đắt. Cột "Cha" là bản đổi một thứ so với.

### A. Không cần train lại (chạy trên máy, vài phút với 1 luồng CPU)

**A1. TTA khi dự đoán** (`model.predict(..., augment=True)` hoặc `model.val(augment=True)`)
- Ý tưởng: dự đoán thêm trên ảnh lật và đổi tỉ lệ rồi gộp lại.
- Rủi ro: TTA của ultralytics dùng tỉ lệ 1 / 0.83 / 0.67, tức **thu nhỏ**, có thể làm hại logo
  nhỏ. Đo riêng nhóm logo nhỏ, không chỉ nhìn mAP tổng.

**A2. Gộp 3 seed e11 (ensemble, Weighted Box Fusion)**
- Bằng chứng: trong 53 box bị sót của 3 seed e01, 38 box chỉ bị 1–2 seed sót. Các seed bỏ sót
  những logo khác nhau, nên gộp lại có thể bắt được phần đó.
- Cách làm: `pip install ensemble-boxes`, chạy 3 `best.pt` của e11, gộp bằng
  `weighted_boxes_fusion` (toạ độ chuẩn hoá 0–1). Cần viết script nhỏ.
- Chi phí khi dùng thật: chậm 3×.

**A3. Suy luận cắt ô (SAHI)**: chia ảnh 640 thành các ô 320 chồng nhau, phóng mỗi ô lên 640.
- Ý tưởng: logo nhỏ to gấp đôi khi vào mô hình.
- Bằng chứng ngược: suy luận ở 960 với mô hình train ở 640 đã kém hơn, do lệch tỉ lệ. SAHI cũng
  phóng to như vậy, nên chỉ nên thử **sau** khi có mô hình train ở độ phân giải cao (B2), hoặc
  train trên ô cắt.

### B. Cần train (Kaggle, mỗi job ~30–60 phút, so với e11 trên valid)

**B1. Đầu dò P2** (thêm tầng dò ở stride 4)
- Ý tưởng: YOLO chuẩn dò ở stride 8 / 16 / 32. Logo 16–22 px chỉ chiếm 2–3 ô ở stride 8;
  stride 4 cho gấp đôi độ phân giải đặc trưng.
- Cách làm: ultralytics 8.4 có sẵn `yolo26-p2.yaml`, YOLO11 thì không có. Config:
  `parent: e12_yolo26s_mixup30`, `model: yolo26s-p2.yaml`, `train: {pretrained: yolo26s.pt}`.
  Khoá `pretrained` để nạp trọng số COCO cho các tầng trùng; tầng P2 học từ đầu. Cần chạy smoke
  test trên máy (`scripts/train.py ... --device cpu`, 1 epoch) để chắc trọng số được nạp.
- So với: e12 (YOLO26s + mixup, 0.526), cùng kiến trúc gốc. Chậm hơn ~1,5×, tốn bộ nhớ hơn.

**B2. Train ở độ phân giải cao trên mô hình đủ sức chứa** (`imgsz: 960` hoặc `1280`, cha e11)
- Bằng chứng: e05 (960) thất bại trên n, nhưng augment cũng từng thất bại trên n rồi thắng trên s.
- Chi phí: 960 chậm ~2×, 1280 chậm ~4×; có thể phải giảm `batch`. Nhớ suy luận cùng `imgsz`.

**B3. Tăng trọng số loss của box** (`box: 7.5` → `10`, cha e11)
- Nhắm vào khung lỏng (chỉ ~55% logo nhỏ khớp chặt). Bằng chứng yếu hơn B1/B2; nếu thử, đo
  `tight_small` (tỉ lệ IoU ≥ 0.75 trong các logo nhỏ đúng).

**B4. Lấy mẫu lại ảnh có logo nhỏ** (oversampling)
- Ý tưởng: ảnh có logo nhỏ xuất hiện nhiều hơn trong mỗi epoch. Ultralytics không có sẵn: lặp
  lại đường dẫn ảnh trong file danh sách train khi `prepare_data.py` sinh dataset.
- Rủi ro: overfit vào chính các ảnh đó. Mixup 0.3 giúp phần nào.

**B5. Dán logo nhỏ (copy-paste)**
- `copy_paste` của ultralytics cần nhãn polygon, mình chỉ có box. Muốn làm phải tự cắt logo từ
  ảnh train, thu nhỏ rồi dán vào ảnh khác (offline). Tốn công; để sau B1–B4.

### C. Dữ liệu (đòn bẩy lớn nhất, tốn công nhất)

**C1. Kiểm lại nhãn logo nhỏ**
- Bằng chứng: trên train chỉ 85% logo nhỏ khớp chặt, so với ~99% logo vừa và lớn.
- Cách làm: lọc `reports/analysis/*_train/gt.csv` lấy logo nhỏ có IoU < 0.75 hoặc bị sót, vẽ box
  nhãn chồng box dự đoán (như `notebooks/03_analyze_e01.ipynb`), sửa nhãn lệch.
- Lưu ý: sửa nhãn valid/test thì mọi kết quả cũ phải chấm lại; ghi rõ trong nhật ký.

**C2. Thêm ảnh logo nhỏ từ nguồn khác** (bộ dữ liệu logo xe công khai, hoặc tự chụp/gán nhãn)
- Mỗi hãng hiện chỉ có ~30 ảnh train. Cần kiểm giấy phép, và chỉ thêm vào **train**; không đụng
  valid/test để kết quả còn so được với trước.

## 4. Thứ tự đề xuất

1. **A2 (gộp 3 seed) và A1 (TTA)**: miễn phí, có ngay câu trả lời.
2. **B1 (P2) và B2 (imgsz 960 trên e11)**: chung một notebook, mỗi job seed 0.
3. **C1 (kiểm nhãn)**: song song với bước 2 nếu có người rảnh; không cần GPU.
4. B3, B4, B5 và C2 nếu còn thời gian.

## 5. Cách đo cho đúng

- Chỉ so trên **valid**. Ngoài mAP50-95 tổng, báo thêm cho logo nhỏ: tỉ lệ tìm đúng (`ok_small`),
  khung chặt (`tight_small`), và tìm đúng theo cạnh 16–24 / 24–32 px. Lấy từ `scripts/analyze_run.py`
  (file `gt.csv`, cột `size`, `side_px`, `outcome`, `iou`).
- Viết kết quả kỳ vọng trước khi chạy, ví dụ "logo nhỏ tìm đúng > 80%, mAP tổng không giảm".
- 1 seed phải hơn trung bình e11 (0.533) ít nhất 0.02; thắng thì xác nhận bằng seed 1, 2.
- Tập **test** đã chấm một lần (2026-12-30). Chỉ chấm lại khi có bản chốt mới đã thắng trên
  valid với 3 seed; báo cả kết quả cũ lẫn mới.
- Phân tích trên máy dùng 1 luồng CPU (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) để máy
  không bị lag.
