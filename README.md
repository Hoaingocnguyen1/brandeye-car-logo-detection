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
runs/                  chỉ giữ chỉ số + weights/best.pt của mỗi run
data/, build/          không nằm trong git
tests/                 unit test các phần thuần
```

## Kết quả (2026-12-29)

mAP50-95 trên valid. Mốc gốc e01 (YOLO11n, 3 seed) đạt **0.502 ± 0.010**. Vòng augment
(e05, e06a–d) và đóng băng backbone (e08) không vượt mốc. **e03_yolo11s đạt 0.515**: bỏ sót ít
hơn, logo nhỏ tốt hơn, nhưng mới có 1 seed nên đang chờ xác nhận. Bảng đầy đủ và việc tiếp theo:
[docs/huong_dan_nhom.md](docs/huong_dan_nhom.md), [reports/results.md](reports/results.md).
