# brand-eye: phát hiện logo hãng xe bằng deep learning

Phát hiện (vị trí + tên hãng) logo của **33 hãng xe** trong ảnh, trên
[haydarkadioglu/brand-eye-dataset](https://huggingface.co/datasets/haydarkadioglu/brand-eye-dataset)
(1.404 ảnh 640×640, nhãn YOLOv8). Mô hình chính: YOLO (ultralytics), đi từ mốc gốc lên từng
bậc, mỗi bậc đổi một thứ.

- Dữ liệu và cách xử lý: [docs/data_processing.md](docs/data_processing.md),
  hình minh hoạ ở [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- Kế hoạch thí nghiệm, có nên dùng YOLO không: [docs/experiment_plan.md](docs/experiment_plan.md).
- **Thành viên mới: đọc [docs/huong_dan_nhom.md](docs/huong_dan_nhom.md)**: đã chạy những gì,
  cách chạy một thí nghiệm trên Kaggle và đưa kết quả về repo.

## Cài đặt

**Máy cá nhân (CPU, để xử lý dữ liệu, EDA, đọc kết quả):** conda env `dl`, đã tạo sẵn trên máy này.

```bash
conda create -n dl -c conda-forge python=3.12 pip
conda activate dl
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

**Huấn luyện:** trên GPU Kaggle. Cách đang dùng là tạo notebook bằng
`scripts/kaggle_manual.py notebook`, import lên kaggle.com rồi Run All
([docs/huong_dan_nhom.md](docs/huong_dan_nhom.md)). Đẩy job chạy nền từ terminal bằng
`scripts/kaggle_job.py` cũng được, nhưng job hay bị kẹt hàng chờ GPU
([docs/kaggle.md](docs/kaggle.md)). Cách khác: Colab theo
[notebooks/02_train_colab.ipynb](notebooks/02_train_colab.ipynb).
Trên CPU (i7-14700) mỗi epoch YOLO11n ở ảnh 640 mất ~3 phút.

## Quy trình

```bash
# 1. Dữ liệu
python scripts/download_data.py              # -> data/raw/brand-eye/
python scripts/prepare_data.py               # -> data/processed/regroup/ + reports/data_audit/

# 2. Thí nghiệm (mỗi lần một bậc, xem docs/experiment_plan.md)
python scripts/train.py e00_smoke --device cpu               # kiểm pipeline ở máy, ~20 giây
python scripts/kaggle_job.py push e01_baseline               # mốc gốc, chạy trên GPU Kaggle
python scripts/kaggle_job.py push e01_baseline --seed 1      # đo mức nhiễu
python scripts/kaggle_job.py pull e01_baseline --wait        # kéo kết quả về runs/ + reports/
python scripts/compare_runs.py                               # bảng so sánh -> reports/results.md
# (có GPU ở máy thì thay bằng: python scripts/train.py e01_baseline --device 0)

# 3. Phân tích lỗi trên valid, chốt bằng test ở cuối
python scripts/evaluate.py e02_no_flip
python scripts/evaluate.py <bản_chốt> --split test

# Test
python -m pytest -q
```

## Cấu trúc

```
configs/experiments/   mỗi file một thí nghiệm: parent + hypothesis + thứ được đổi
src/brandeye/          đọc/kiểm nhãn, tìm ảnh trùng, chia split theo nhóm, gộp cấu hình
scripts/               download, prepare, train, evaluate, compare_runs, kaggle_job
notebooks/             01_eda (chạy ở máy), 02_train_colab (chạy trên GPU)
docs/                  xử lý dữ liệu, kế hoạch thí nghiệm, chạy trên Kaggle
reports/               data_audit/, results.csv, eval/ (sinh ra khi chạy)
runs/                  chỉ số của mọi run; weights/best.pt của mô hình cuối, các mốc và run cũ
data/, build/          không nằm trong git
tests/                 unit test các phần thuần
```

## Kết quả (2026-12-30)

**Mô hình cuối: YOLO11s + mixup 0.3, không dừng sớm** (`e11_s_mixup30`, trọng số
`runs/e11_s_mixup30/weights/best.pt`). Chọn bằng valid; tập test chỉ chấm **một lần** sau khi
chốt. Mỗi dòng là trung bình 3 seed:

| Mô hình | mAP50-95 valid | mAP50-95 test | mAP50 test | Bỏ sót (test) |
|---|---:|---:|---:|---:|
| e01 YOLO11n, mặc định (mốc gốc) | 0.502 ± 0.010 | 0.455 ± 0.006 | 0.753 | 21% |
| e03 YOLO11s | 0.513 ± 0.005 | 0.461 ± 0.016 | 0.750 | 17% |
| **e11 YOLO11s + mixup 0.3** | **0.533 ± 0.014** | **0.479 ± 0.015** | **0.790** | **17%** |

Bản trọng số dùng (seed 0) đạt test mAP50-95 0.491, mAP50 0.814.

Những gì đã học được qua 13 bậc thí nghiệm:
- **Augment chỉ có ích khi mô hình đủ sức chứa.** Trên YOLO11n mọi augment thêm đều không giúp,
  kể cả mixup. Trên YOLO11s, mixup cho phần tăng chính. Riêng n → s chỉ +0.006 trên test.
- **Mixup 0.3 là tốt nhất** (0.15 < 0.3 > 0.5). Với mixup, `patience` 30 có lúc dừng train
  trước pha learning rate thấp, nên mô hình cuối dùng `patience: 100`.
- **Không giúp:** ảnh 960, xoay/nghiêng, phóng to, đóng băng backbone, YOLO11m (ngang s, chậm
  1,8×), YOLO26s, cosine LR 200 epoch.
- **Điểm yếu còn lại:** logo nhỏ (< 32 px) chỉ tìm đúng ~68% trên test, trong khi logo vừa
  ~88%; test có 50% logo nhỏ nên thấp hơn valid ~0.05.
  Các hướng có thể thử tiếp: [docs/huong_xu_ly_logo_nho.md](docs/huong_xu_ly_logo_nho.md).

Nhật ký từng bậc kèm bằng chứng: [docs/experiment_plan.md](docs/experiment_plan.md) (§5, §6).
Bảng mọi run: [reports/results.md](reports/results.md).

### Dùng mô hình

```python
from ultralytics import YOLO

model = YOLO("runs/e11_s_mixup30/weights/best.pt")
results = model.predict("anh_xe.jpg", conf=0.25)
results[0].show()  # hoặc results[0].boxes: toạ độ, hãng, độ tin cậy
```

Chấm lại trên test: `python scripts/evaluate.py e11_s_mixup30 --split test`.
