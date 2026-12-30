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
| 7 | `e07_longer_cos` | e03 | 200 epoch, patience 50, cosine LR | e03 đạt đỉnh sớm (ep 28–63) rồi tụt; e04 chưa bão hoà ở ep 100 | Giữ được đỉnh, ≥ 0.533 |
| 8 | `e08_freeze10` | e01 | `freeze: 10` (đóng băng backbone) | Overfit: augment mạnh chỉ làm tụt train, valid không tăng (vòng augment 1) | Train giảm, valid ≥ 0.52 |
| 9 | `e09_yolo11m` | e03 | s → m (9,4M → 20M tham số) | n → s đã tăng 0.502 → 0.513, bỏ sót giảm | ≥ 0.533, hoặc chạm trần dữ liệu |
| 10 | `e10_s_mixup` | e03 | `mixup: 0.15` | s overfit (đỉnh sớm rồi tụt); trên n mixup thu hẹp khoảng train–valid nhất nhưng n thiếu sức chứa | Đường cong không tụt về cuối, ≥ 0.533 |
| 11 | `e11_s_mixup30` | e10 | `mixup: 0.3` | e10 thắng (+0.028), đường cong vẫn lên ở ep 100 | ≥ trung bình e10 + 0.02 thì dùng 0.3 |
| 11b | `e11b_s_mixup30_nostop` | e11 | `patience: 100` (không dừng sớm) | e10 seed 1, 2 bị dừng sớm trước pha LR thấp | Trung bình 3 seed (seed 0 của e11 + seed 1, 2) ≥ 0.533 thì e11 thành mốc mới |
| 10b | `e10b_s_mixup_nostop` | e10 | `patience: 100` | Kiểm giả thuyết dừng sớm; so 0.15 với 0.3 công bằng | Seed 1, 2 tăng về cuối như seed 0 |
| 12 | `e12_yolo26s_mixup30` | e11b | YOLO11s → YOLO26s | e04 có đường cong ổn định nhất, chưa bão hoà, ít nhầm hãng; chưa thử cùng mixup | ≥ 0.553 (mốc e11 + 0.02) |
| 13 | `e13_s_mixup50` | e11b | `mixup: 0.5` | Mixup 0.3 hơn 0.15 ở cả 3 seed: chưa chắc đã chạm đỉnh | ≥ 0.553; so cùng seed 0 với e11 (0.548) |

Vòng final_tune (2026-12-30): `python scripts/kaggle_manual.py notebook e12_yolo26s_mixup30
e13_s_mixup50 --seeds 0 --name final_tune`. Không job nào đạt thì chốt e11 và chấm tập test.

Vòng nostop_confirm (2026-12-30): `python scripts/kaggle_manual.py notebook
e11b_s_mixup30_nostop:1,2 e10b_s_mixup_nostop:1,2 --name nostop_confirm`. Seed 0 của e10 và e11
chưa từng bị dừng sớm nên dùng lại cho bộ 3 seed.

Vòng mixup_confirm (2026-12-30): `python scripts/kaggle_manual.py notebook e10_s_mixup:1,2
e11_s_mixup30:0 --name mixup_confirm`. Nhận e10 làm mốc mới nếu trung bình 3 seed ≥ 0.533.

Vòng s_round2 (2026-12-29): `python scripts/kaggle_manual.py notebook e07_longer_cos e09_yolo11m
e10_s_mixup --seeds 0 --name s_round2`. Không thử lại e06b/e06d trên s: cả hai làm hỏng logo nhỏ
do dữ liệu (~43% box < 32 px), không do cỡ mô hình.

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
| e03_yolo11s (3 seed) | 0.513 ± 0.005 | +0.012 | Seed 0/1/2 = 0.515 / 0.517 / 0.507, cả 3 trên trung bình mốc, dao động nhỏ hơn mốc một nửa. Trung bình 3 seed: bỏ sót 13% (mốc 17%), logo nhỏ đúng 77% (mốc 70%), mAP75 0.544 (mốc 0.505). Đỉnh sớm (ep 28 / 45 / 63) | Nhận yolo11s làm cha mới |
| e04_yolo26s | 0.508 | −0.006 so với e03 | Ngang e03 (trong nhiễu). Đường cong ổn định nhất: trung bình ep 41–78 = 0.499 (e03: 0.477–0.489), 5 epoch cuối 0.504, chưa dừng sớm ở ep 100. Sai hãng chỉ 3%; chậm hơn ~30% (31 phút) | Không thay e03; ghi nhận chưa bão hoà |
| e07_longer_cos | 0.502 | −0.011 | Đỉnh ở ep 37 rồi dừng sớm ep 87 (patience 50): cosine trải trên 200 epoch nên tới ep 87 LR vẫn cao, chưa kịp hạ. Bỏ sót 18%, logo lớn 55% | Loại (không phải phép thử công bằng cho cosine ở 100 epoch) |
| e09_yolo11m | 0.516 | +0.003 | Ngang e03: sức chứa đã bão hoà ở s. Logo vừa tốt lên (91%) nhưng logo lớn 55%; chậm 1,8× (43,5 phút) | Loại |
| e10_s_mixup | 0.541 | **+0.028** | Vượt ngưỡng 0.533, cao hơn seed tốt nhất của e03 (0.517). Không dừng sớm, đỉnh ở ep 79, trung bình ep 41–78 = 0.503 (cao nhất từ trước tới giờ), 5 epoch cuối 0.513. Bỏ sót 10% (e03: 13%), logo nhỏ 79%, mAP75 0.556. Train 0.795: khoảng train–valid không hẹp lại; mixup có tác dụng vì làm chậm overfit để mô hình học được lâu hơn | Giữ; xác nhận bằng seed 1, 2 |
| e10_s_mixup (3 seed) | 0.522 ± 0.017 | +0.008 so với e03 | Seed 0/1/2 = 0.541 / 0.510 / 0.514, dưới ngưỡng 0.533. Nhưng seed 1, 2 bị dừng sớm ở ep 74 / 68 (patience 30), trước pha LR thấp. Tới ep 58 cả 3 seed ngang nhau (0.519 / 0.515 / 0.514); seed 0 tăng thêm +0.024 chỉ sau ep 58. Phép so bị lẫn với dừng sớm | Chưa kết luận; chạy lại seed 1, 2 không dừng sớm |
| e11_s_mixup30 | 0.548 | +0.007 so với e10 cùng seed 0 | Cao nhất từ trước tới nay. Không dừng sớm, đỉnh ep 81, 5 epoch cuối 0.530. Sai hãng 2,5% (thấp nhất), logo vừa 91%, logo lớn 72%, mAP50 0.891. Tới ep 58 đã đạt 0.536 (e10 seed 0: 0.519) | Ứng viên mốc mới; cần seed 1, 2 không dừng sớm |
| e10 không dừng sớm (3 seed) | 0.524 ± 0.016 | +0.011 so với e03 | Seed 1 ra lại đúng 0.5102 (đỉnh ep 44, train tất định), không tăng về cuối; seed 2 tăng 0.514 → 0.522 ở ep 77. Giả thuyết dừng sớm chỉ đúng một phần (+0.003 trên trung bình); seed 0 = 0.541 phần lớn do may | Không giữ riêng; thua e11 ở cả 3 seed |
| **e11 mixup 0.3 không dừng sớm (3 seed)** | **0.533 ± 0.014** | **+0.020** | Seed 0/1/2 = 0.548 / 0.519 / 0.531: seed thấp nhất vẫn cao hơn seed tốt nhất của e03 (0.517). Cùng seed luôn hơn e10 (+0.007 / +0.009 / +0.009). Trung bình 3 seed so với e03: logo vừa 92% (86%), sai hãng 4% (6%), mAP75 0.568 (0.544), mAP50 0.874 (0.848); logo nhỏ không đổi (76% vs 77%), logo lớn 67% (66%) | **Nhận làm mốc mới**: mixup 0.3 + patience 100 (`e11b_s_mixup30_nostop`) |
| e12_yolo26s_mixup30 | 0.526 | −0.022 so với e11 cùng seed 0 | Mixup cũng giúp YOLO26s (e04 0.508 → 0.526), đường cong ep 41–78 cao nhất (0.509), nhưng thua YOLO11s + mixup ở cùng seed; chậm hơn (33,5 phút) | Không thay |
| e13_s_mixup50 | 0.511 | −0.037 so với e11 cùng seed 0 | Mixup 0.5 quá mạnh: đỉnh ep 60, đường cong 0.491. Mixup 0.3 là điểm tối ưu (0.15 < 0.3 > 0.5) | Loại |
| **Chốt** | | | Không job nào vượt mốc e11 + 0.02 | **Mô hình cuối: e11 (YOLO11s + mixup 0.3, patience 100)**; trọng số dùng: `runs/e11_s_mixup30/weights/best.pt` (valid cao nhất 0.548) |

## 6. Kết quả trên tập test (chấm một lần, 2026-12-30)

Tập test (197 ảnh, 200 box) chỉ dùng một lần sau khi đã chốt mô hình bằng valid. Báo trung bình 3 seed
để không chọn seed may trên test. Số liệu: `reports/analysis/test_metrics.csv`,
`test_per_class.csv`, phân tích lỗi `reports/analysis/*_test/`.

| Mô hình | mAP50-95 test | mAP50 test | mAP75 test | Bỏ sót | Logo nhỏ đúng | mAP50-95 valid |
|---|---:|---:|---:|---:|---:|---:|
| e01 YOLO11n (mốc gốc) | 0.455 ± 0.006 | 0.753 | 0.474 | 21% | 63% | 0.502 ± 0.010 |
| e03 YOLO11s | 0.461 ± 0.016 | 0.750 | 0.485 | 17% | 65% | 0.513 ± 0.005 |
| **e11 YOLO11s + mixup 0.3** | **0.479 ± 0.015** | **0.790** | **0.497** | **17%** | **68%** | **0.533 ± 0.014** |

- Thứ tự e01 < e03 < e11 giữ nguyên trên test. e11 hơn e01 +0.024 (valid: +0.031).
- Tăng n → s một mình chỉ +0.006 trên test (trong nhiễu); phần tăng chính đến từ mixup khi mô hình
  đủ sức chứa.
- Test thấp hơn valid ~0.05: test có 50% logo nhỏ (valid 39%) — loại khó nhất — và valid đã được
  dùng để chọn epoch, chọn cấu hình nên lạc quan hơn.
- Hãng yếu trên test: landrover (1 box), mazda, tesla, mitsubishi (≤ 5 box/hãng nên số theo hãng
  rất nhiễu).
- Trọng số e11 seed 0 (bản dùng): test 0.491, mAP50 0.814.
