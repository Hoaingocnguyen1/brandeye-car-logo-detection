# Xử lý dữ liệu brand-eye-dataset

Số liệu dưới đây đo ngày 2026-12-28 trên bản `main` của
[haydarkadioglu/brand-eye-dataset](https://huggingface.co/datasets/haydarkadioglu/brand-eye-dataset).
Hình minh hoạ cho từng bước nằm trong `notebooks/01_eda.ipynb`.

## 1. Dữ liệu gốc

| | train | valid | test | tổng |
|---|---:|---:|---:|---:|
| Ảnh | 1.059 | 214 | 131 | 1.404 |
| Box | 1.082 | 232 | 138 | 1.452 |

- **Bài toán: object detection**, 33 lớp (hãng xe). Nhãn YOLOv8: `class cx cy w h` chuẩn hoá [0, 1].
- Ảnh xuất từ Roboflow, đã **kéo giãn (stretch) về 640×640**, không augmentation.
- 1.300 ảnh có đúng 1 box, 61 ảnh có 2–5 box, 43 ảnh không có box (ảnh nền).
- License: dataset card ghi Apache-2.0, còn `data.yaml` và README của Roboflow ghi CC BY 4.0.
  Nếu công bố thì trích nguồn theo CC BY 4.0.

## 2. Những gì phát hiện được và cách xử lý

| # | Phát hiện | Ảnh hưởng | Xử lý (trong `scripts/prepare_data.py`) |
|---|---|---|---|
| 1 | 3 tên lớp sai chính tả: `pegout`, `wolksvogen`, `cherry` | Chỉ ảnh hưởng báo cáo | Đổi tên hiển thị thành peugeot, volkswagen, chery; **giữ chỉ số lớp** |
| 2 | Nhãn đúng định dạng; có 1 box suy biến (volvo, cao 2 px ở mép dưới ảnh) | Box rác trong train | Loại box có cạnh < 3 px; nhãn được ghi lại từ bảng đã lọc |
| 3 | 43 ảnh nền | Có ích: làm mẫu âm, giảm báo nhầm | Giữ lại |
| 4 | **Logo rất nhỏ**: trung vị 35 px, ~43% box < 32 px (nhóm "small" của COCO) | Khó nhất của bài toán; YOLO giảm độ phân giải 8–32 lần | Không thu nhỏ ảnh; thử `imgsz` lớn hơn trong thí nghiệm (e05) |
| 5 | **Rò rỉ dữ liệu**: 81 cặp ảnh trùng nằm ở hai split khác nhau (cùng ảnh shutterstock, crop lệch hoặc có/không watermark) | mAP trên valid/test gốc bị **thổi phồng**, vì mô hình đã thấy chính ảnh đó lúc train | Chia lại theo nhóm ảnh trùng (`regroup`, mục 3) |
| 6 | Lớp ít dữ liệu: rangerover 7 box train, landrover 12, porsche 16 | AP của các lớp này dao động mạnh | Không oversample ở bước đầu; theo dõi qua AP từng lớp. Nếu landrover/rangerover nhầm nhau nhiều thì cân nhắc gộp |
| 7 | Nhãn chưa đầy đủ: có logo thấy rõ nhưng không được gán (ví dụ chữ TESLA trên toà nhà) | Dự đoán đúng bị tính là báo nhầm (FP), precision đo được thấp hơn thực tế | Không tự gán thêm; ghi nhận khi phân tích lỗi FP |
| 8 | Logo là chữ/hình bất đối xứng | Lật ngang (augmentation mặc định) tạo ra logo không tồn tại | Thử `fliplr=0` (e02) |

### Tìm ảnh trùng như thế nào

- Mỗi ảnh tính 2 perceptual hash (pHash 64 bit): toàn ảnh, và vùng giữa (cắt 10% hai bên,
  10% trên, 15% dưới). Vùng giữa giúp bỏ dải watermark `shutterstock.com - ...` ở đáy.
- Khoảng cách của một cặp ảnh = min(khoảng cách 2 loại hash). Ngưỡng **≤ 10 bit**, chọn bằng
  cách xem tay các cặp ở từng mức: ≤ 10 gần như luôn là cùng một ảnh; 12–14 lẫn cả ảnh trùng
  và ảnh khác.
- Ảnh trùng được gom thành nhóm theo kiểu bắc cầu (A≈B, B≈C thì A, B, C chung một nhóm).
- Giới hạn: pHash vẫn có thể sót vài cặp trùng ở 12–14 bit. Muốn chặt hơn thì so embedding
  (DINOv2/CLIP) bằng cosine similarity.

## 3. Ba cách chia split

```bash
python scripts/prepare_data.py --split-mode regroup      # mặc định
python scripts/prepare_data.py --split-mode drop-leaks
python scripts/prepare_data.py --split-mode original
```

| Chế độ | train | valid | test | Lớp thiếu ở valid | Lớp thiếu ở test | Ghi chú |
|---|---:|---:|---:|---|---|---|
| `original` | 1.059 | 214 | 131 | porsche | chery | Có rò rỉ, chỉ để đo mức thổi phồng (e01c) |
| `drop-leaks` | 1.059 | 182 | 100 | mazda, porsche | chery, mazda | Sạch, nhưng **mazda mất hết ảnh đánh giá** |
| **`regroup`** | 1.010 | 197 | 197 | – | – | Sạch, đủ 33 lớp ở mỗi split |

`regroup`: gom ảnh trùng thành nhóm, mỗi nhóm lấy lớp chiếm đa số làm đại diện, rồi chia
70/15/15 theo nhóm **trong từng lớp** (stratified group split, `seed=0`). Bản sao của một ảnh
luôn nằm cùng một split. Kết quả không so trực tiếp được với con số tác giả công bố (mAP50
0,808 trên split gốc), nhưng con số đó vốn đã bị thổi phồng.

Valid/test vẫn mỏng: landrover và rangerover chỉ có 1 box mỗi split, porsche 2 box. Vì vậy:
- Chọn hướng dựa trên **mAP50-95 tổng trên valid**; AP từng lớp chỉ dùng để tìm lớp yếu.
- Trước khi so thí nghiệm, đo **mức nhiễu**: chạy e01 với 2–3 seed (`--seed 1`, `--seed 2`).
  Chênh lệch nhỏ hơn mức dao động giữa các seed thì coi là chưa rõ.

## 4. File đầu ra

```
data/raw/brand-eye/                     bản tải về, không sửa
data/processed/<chế_độ>/{train,valid,test}/{images,labels}/
data/processed/<chế_độ>/dataset.yaml    đường dẫn tuyệt đối, dùng thẳng cho ultralytics
reports/data_audit/<chế_độ>/
    summary.json                        tóm tắt
    boxes_per_class.csv                 box mỗi lớp theo split gốc
    boxes_per_class_processed.csv       box mỗi lớp sau xử lý
    split_plan.csv                      mỗi ảnh: split gốc, nhóm trùng, split đích
    near_duplicates.csv                 các cặp gần trùng và khoảng cách
    label_issues.csv                    lỗi nhãn và ảnh nền
```
