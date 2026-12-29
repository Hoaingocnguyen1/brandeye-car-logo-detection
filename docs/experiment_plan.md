# Kế hoạch thí nghiệm: đi từ mốc gốc, mỗi bậc đổi một thứ

## 1. Nguyên tắc

1. **Mốc gốc trước, cải tiến sau.** Bậc đầu tiên là mô hình đơn giản nhất chạy được đầu–cuối
   với tham số mặc định. Mọi bậc sau so với nó.
2. **Mỗi bậc đổi đúng một thứ** so với bậc cha (`parent:` trong file cấu hình). Đổi hai thứ cùng
   lúc thì không biết mAP tăng/giảm là do cái nào.
3. **Viết giả thuyết trước khi chạy** (`hypothesis:`): mình nghĩ thay đổi này giúp vì sao, dự
   kiến tăng bao nhiêu. Chạy xong đối chiếu với dự kiến; sai dự kiến thì tìm hiểu vì sao trước
   khi đi tiếp.
4. **Cùng dữ liệu, cùng seed, cùng tập valid** cho mọi bậc. Chỉ số chọn hướng: **mAP50-95
   trên valid**. Test chạy một lần ở cuối.
5. **Biết mức nhiễu.** Chạy mốc gốc với 2–3 seed để biết mAP dao động bao nhiêu. Với ~200 ảnh
   valid, dự kiến khoảng ±0,01. Chênh lệch nhỏ hơn mức đó là "trong nhiễu", chưa kết luận.
6. **Thắng thì giữ và đi tiếp từ đó; thua thì bỏ và quay về cha.** Bậc sau luôn lấy bản thắng
   gần nhất làm `parent`.
7. **Nhìn lỗi, không chỉ nhìn một con số.** Sau mỗi bậc, xem AP từng lớp, confusion matrix,
   ảnh dự đoán. Loại lỗi chiếm đa số quyết định bậc tiếp theo nên thử gì.

Bảng kết quả sinh tự động: `python scripts/compare_runs.py` → `reports/results.md`, có sẵn cột
chênh lệch so với cha và kết luận (giữ / bỏ / trong nhiễu).

## 2. Các bậc đã chuẩn bị

| Bậc | Cấu hình | Cha | Đổi gì | Vì sao thử | Dự kiến |
|---|---|---|---|---|---|
| 0 | `e00_smoke` | – | 1 epoch, 20% ảnh, ảnh 320 | Kiểm pipeline chạy thông | Không dùng để so sánh |
| 1 | `e01_baseline` | – | YOLO11n pretrained COCO, mặc định | Mốc gốc | – |
| 1b | `e01b_scratch` | e01 | Không pretrained | Đo lợi ích của transfer learning | Kém xa e01 (chỉ ~1.000 ảnh) |
| 1c | `e01c_original_split` | e01 | Split gốc có rò rỉ | Đo mức thổi phồng do ảnh trùng | mAP "đẹp" hơn e01 một cách giả tạo |
| 2 | `e02_no_flip` | e01 | `fliplr: 0` | Logo bất đối xứng, lật tạo logo không tồn tại | Tăng nhẹ |
| 3 | `e03_yolo11s` | e01 | n → s (2,6M → 9,4M tham số) | Thêm sức chứa | Tăng, có thể overfit |
| 4 | `e04_yolo26s` | e01 | YOLO11s → YOLO26s | So kiến trúc mới cùng cỡ | Tương đương hoặc tăng ở vật nhỏ |
| 5 | `e05_imgsz_960` | e01 | `imgsz: 960` | Bỏ sót logo nhỏ, khung lệch ở logo nhỏ (notebook 03) | AP logo nhỏ tăng; chậm ~2× |
| 6a | `e06a_close_mosaic30` | e01 | `close_mosaic: 30` | Mosaic: chỉ 3% box là logo lớn còn nguyên, 24% box bị cắt (notebook 04) | Logo lớn tìm đúng > 64% |
| 6b | `e06b_geometric` | e01 | `degrees 10, shear 2, perspective 0.0005` | Overfit, thiếu đa dạng góc chụp | Khoảng cách train–valid hẹp lại |
| 6c | `e06c_mixup` | e01 | `mixup: 0.15` | Overfit, ~30 ảnh / hãng | Khoảng cách train–valid hẹp lại |
| 6d | `e06d_scale_zoom` | e01 | `scale: [0.7, 1.8]` | Augment mặc định lệch về logo nhỏ (56% vs valid 39%) | Logo vừa/lớn tốt lên |
| 7 | `e07_longer_cos` | bản thắng* | 200 epoch, cosine LR | mAP valid gần phẳng ở epoch 100 → để cuối | Tăng nhẹ |
| 8 | `e08_freeze10` | e01 | `freeze: 10` (đóng băng backbone) | Overfit: augment mạnh chỉ làm tụt train, valid không tăng (vòng augment 1) | Train giảm, valid ≥ 0.52 |

Vòng augment (2026-12-29): e05 + e06a–d chạy chung một notebook Kaggle
(`python scripts/kaggle_manual.py notebook e05_imgsz_960 e06a_close_mosaic30 e06b_geometric
e06c_mixup e06d_scale_zoom --seeds 0 --name aug_round1`). Sau đó ghép các thay đổi thắng và xác
nhận bằng 2–3 seed.

\* Đổi `parent` thành bản **thắng** ở bậc trước trước khi chạy. Ví dụ e02 không thắng e01 thì
`e03_yolo11s.yaml` đặt `parent: e01_baseline`.

Thêm bậc mới: tạo `configs/experiments/eXX_ten.yaml` với `parent`, `hypothesis` và đúng các tham
số cần đổi. Tham số nào của `YOLO.train()` cũng đặt được trong `train:`.

## 3. Đọc lỗi để chọn bậc tiếp theo

Sau mỗi bậc, trước khi chọn bậc kế: chạy phân tích lỗi rồi đọc theo bảng dưới.

```powershell
python scripts/analyze_run.py <run>                   # valid: Đúng / Sai hãng / Lệch khung / Bỏ sót
python scripts/analyze_run.py <run> --split train     # so với train để biết overfit hay underfit
```

Mẫu đầy đủ (biểu đồ + ảnh lỗi + kết luận): `notebooks/03_analyze_e01.ipynb`.

| Triệu chứng (sau `scripts/evaluate.py`) | Nguyên nhân thường gặp | Thử |
|---|---|---|
| Recall thấp, sót chủ yếu logo nhỏ | Độ phân giải không đủ | `imgsz` 960/1280; mô hình có head P2; SAHI (cắt ảnh thành ô khi suy luận) |
| Phát hiện đúng chỗ nhưng sai hãng (confusion matrix lệch khỏi đường chéo) | Phân loại yếu, ít mẫu mỗi lớp | Mô hình lớn hơn; augmentation màu/độ nét; hướng 2 giai đoạn (mục 4) |
| Báo nhầm logo ở chỗ không có | Thiếu mẫu âm, hoặc nhãn thiếu | Xem ảnh FP: nếu là logo thật chưa gán nhãn thì không phải lỗi mô hình |
| mAP train cao, valid thấp, càng train valid càng giảm | Overfit | Augmentation mạnh hơn, mô hình nhỏ hơn, `patience` thấp hơn |
| Cả train lẫn valid đều thấp | Underfit | Mô hình lớn hơn, train lâu hơn, `imgsz` lớn hơn |
| Một lớp AP ≈ 0 | Lớp đó quá ít dữ liệu, hoặc nhầm với lớp anh em (landrover/rangerover, seat/cupra) | Xem ảnh của lớp đó; cân nhắc gộp lớp hoặc thu thêm dữ liệu |

## 4. Có nên dùng YOLO không?

**Có. YOLO là lựa chọn mặc định đúng cho bộ dữ liệu này:**

- Bài toán là detection, nhãn đã sẵn định dạng YOLO, không phải chuyển đổi.
- Chỉ ~1.000 ảnh train: cần transfer learning từ COCO, mà ultralytics làm sẵn
  (`yolo11n.pt`, `yolo26s.pt`...).
- Train nhanh (T4: vài chục giây mỗi epoch), nên chạy được nhiều bậc thí nghiệm.
- Có sẵn mAP, AP từng lớp, confusion matrix, augmentation, early stopping. Thời gian dành cho
  phân tích dữ liệu và lỗi thay vì viết lại vòng train.

**Khi nào cần thêm hướng khác (để so sánh trong báo cáo hoặc khi YOLO chạm trần):**

| Hướng | Khi nào đáng thử | Ghi chú |
|---|---|---|
| Faster R-CNN (torchvision) | Muốn so detector 2 giai đoạn với 1 giai đoạn | Thường mạnh với vật nhỏ nhưng chậm hơn; phải chuyển nhãn sang định dạng của torchvision |
| RT-DETR (`rtdetr-l.pt` trong ultralytics) | Muốn thử transformer mà không đổi pipeline | Chỉ cần đổi `model:` trong cấu hình; nặng, cần GPU |
| **2 giai đoạn: detector 1 lớp "logo" + bộ phân loại crop** (EfficientNet, hoặc kNN trên embedding DINOv2/CLIP) | Lỗi chủ yếu là **sai hãng** chứ không phải sót logo; hoặc muốn thêm hãng mới không cần train lại detector | Detector chỉ học "logo ở đâu" (1 lớp, nhiều dữ liệu hơn mỗi lớp); bộ phân loại học trên crop phóng to |
| Zero-shot (YOLO-World, OWLv2, Grounding DINO) với prompt "BMW logo"... | Muốn một mốc không cần train để so | Thường kém hơn mô hình đã fine-tune trên logo nhỏ |

Thứ tự đề xuất: đi hết bậc thang YOLO (mục 2) trước. Sau đó, nếu phân tích lỗi cho thấy sai
hãng là chính, thử hướng 2 giai đoạn như một nhánh mới có mốc gốc riêng.

## 5. Nhật ký thí nghiệm

Sau mỗi bậc, ghi vào bảng dưới (số liệu lấy từ `reports/results.md`):

| Bậc | mAP50-95 valid | Δ so với cha | Quan sát chính (lớp yếu, loại lỗi) | Quyết định |
|---|---:|---:|---|---|
| e01_baseline (3 seed) | 0.502 ± 0.010 | – (nhiễu ~0.01 → cần Δ ≥ 0.02) | Train mAP50-95 ~0.77 vs valid 0.50: overfit. Bỏ sót 17% (½ logo nhỏ), khung lệch ở logo nhỏ, logo cận cảnh kém; sai hãng 6% giữa các logo tròn giống nhau, không phải cặp gương. Xem `notebooks/03_analyze_e01.ipynb` | Vòng augment: e05 + e06a–d (cha = e01, notebook 04); hạ e02 xuống cuối |
| e05_imgsz_960 | 0.484 | −0.018 | Không cứu logo nhỏ (tìm đúng 67% vs 68–74%), bỏ sót nhiều hơn, FP nền 15; nhưng khung chặt hơn (mAP75 0.555 vs 0.50–0.52). Dừng sớm ep 78, chậm 1,8× | Không giữ |
| e06a_close_mosaic30 | 0.501 | −0.001 | Logo lớn tìm đúng 62% (kỳ vọng > 64%: trượt); mAP75 0.548 cao hơn mốc, nhưng bỏ sót 24% | Không giữ (hoà) |
| e06b_geometric | 0.474 | −0.028 | Train giảm 0.77→0.68 còn valid cũng giảm: khoảng cách hẹp do hại train, không phải tổng quát tốt hơn; đường cong trung bình ep 41–78 thấp hơn cả 3 seed | Loại |
| e06c_mixup | 0.485 | −0.017 | Dừng sớm ep 78; bỏ sót 23%, sai hãng ít nhất (3%). Train 0.77→0.66, khoảng cách 0.26→0.18 nhưng valid không tăng | Không giữ |
| e06d_scale_zoom | 0.476 | −0.026 | Logo vừa 87% (ngang mốc) nhưng logo nhỏ tụt 62%; đường cong thấp hơn cả 3 seed | Loại |
| Kết luận vòng augment | | | Không thay đổi nào vượt +0.02; augment mặc định đã phù hợp, nút thắt không nằm ở augment | Giữ augment mặc định; sang e03_yolo11s (cha = e01) |
| e03_yolo11s | 0.515 | +0.013 | Chưa đủ +0.02 nhưng mọi chỉ số phụ cùng chiều: đường cong ep 41–78 = 0.487 (trên cả 3 seed 0.457–0.481), bỏ sót 12% (mốc 16–18%), logo nhỏ tìm đúng 76% (mốc 68–74%), mAP75 0.542. Đỉnh sớm ở ep 45 rồi tụt, dừng sớm ep 75 | Xác nhận bằng seed 1, 2 trước khi nhận |
| e08_freeze10 | 0.478 | −0.024 | Train cũng giảm (0.74); logo nhỏ tụt còn 50%, bỏ sót 26%: đặc trưng COCO đóng băng không hợp logo nhỏ. Giả thuyết overfit-do-ghi-đè bị bác | Loại |
