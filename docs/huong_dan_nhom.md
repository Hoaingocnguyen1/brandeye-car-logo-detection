# Hướng dẫn cho thành viên nhóm: chạy thí nghiệm trên Kaggle

Tài liệu này dành cho người mới clone repo: hiện đã chạy những gì, kết quả ra sao, và cách tự
chạy một thí nghiệm trên GPU Kaggle rồi đưa kết quả về repo. Chi tiết kỹ thuật về Kaggle nằm ở
[kaggle.md](kaggle.md), kế hoạch và nhật ký thí nghiệm ở [experiment_plan.md](experiment_plan.md).

## 1. Đã chạy những gì (cập nhật 2026-12-29)

Bài toán: phát hiện logo của 33 hãng xe (vị trí và tên hãng) bằng YOLO, trên 1.404 ảnh. Dữ liệu
được chia lại theo nhóm ảnh gần trùng (`regroup`) gồm 1.010 / 197 / 197 ảnh, để ảnh gần giống
nhau không rơi vào cả train lẫn valid.

Cách làm: bắt đầu từ một mốc gốc, mỗi bước chỉ đổi **một thứ**. Mỗi lần chạy là một seed. Mốc gốc
chạy 3 seed và mAP50-95 của nó lệch chuẩn 0,010 giữa các seed, nên một thí nghiệm 1 seed phải
**hơn trung bình của cha ít nhất 0,02** mới được coi là tốt hơn thật.

Mọi thí nghiệm dưới đây có cha là e01. Chỉ số là mAP50-95 trên tập valid.

| Thí nghiệm | Đổi gì so với e01 | mAP50-95 | Δ | Kết luận |
|---|---|---:|---:|---|
| `e01_baseline` (3 seed) | YOLO11n, tham số mặc định | 0.502 ± 0.010 | – | Mốc gốc. Overfit (train 0.77, valid 0.50) và bỏ sót 17% logo |
| `e05_imgsz_960` | Ảnh vào 960 | 0.484 | −0.018 | Không giúp logo nhỏ, chậm gấp 1,8 lần |
| `e06a_close_mosaic30` | Tắt mosaic ở 30 epoch cuối | 0.501 | −0.001 | Hoà |
| `e06b_geometric` | Xoay, nghiêng, phối cảnh | 0.474 | −0.027 | Kém hơn |
| `e06c_mixup` | Thêm mixup 0.15 | 0.485 | −0.017 | Không giữ |
| `e06d_scale_zoom` | Phóng to nhiều hơn | 0.476 | −0.026 | Kém hơn, logo nhỏ tụt |
| `e08_freeze10` | Đóng băng 10 lớp backbone | 0.478 | −0.024 | Kém hơn, logo nhỏ tụt còn 50% |
| **`e03_yolo11s`** | YOLO11s thay cho n | **0.515** | +0.013 | **Hứa hẹn nhất**: bỏ sót 12% (mốc 16–18%), logo nhỏ tìm đúng 76% (mốc 68–74%). Cần thêm seed để xác nhận |

Hai kết luận chính:
- **Augment mặc định của ultralytics đã đủ.** Tăng augment chỉ làm điểm train giảm, valid không
  tăng theo.
- **Nút thắt là sức chứa của mô hình.** Tăng sức chứa (n → s) thì tốt lên, giảm sức chứa
  (đóng băng backbone) thì kém đi.

**Việc tiếp theo:** chạy `e03_yolo11s` thêm seed 1 và 2 để xác nhận, và chạy `e04_yolo26s` (kiến
trúc mới, cùng cỡ s). Nếu bản s được xác nhận, bước sau là thử bản m và lịch learning rate cosine
(`e07`).

Bảng đầy đủ nằm ở [reports/results.md](../reports/results.md); chạy `python scripts/compare_runs.py`
để tạo lại. Phân tích lỗi của e01 (bỏ sót, sai hãng, theo kích thước logo) nằm ở
[notebooks/03_analyze_e01.ipynb](../notebooks/03_analyze_e01.ipynb), còn đo augment ở
[notebooks/04_augmentation.ipynb](../notebooks/04_augmentation.ipynb).

## 2. Cài đặt trên máy (làm một lần)

Máy cá nhân chỉ cần CPU: dùng để chuẩn bị dữ liệu, tạo notebook, nhập kết quả và phân tích. Việc
train chạy trên Kaggle.

```bash
conda create -n dl -c conda-forge python=3.12 pip
conda activate dl
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt

python scripts/download_data.py     # tải dataset từ Hugging Face -> data/raw/
python scripts/prepare_data.py      # chia split regroup -> data/processed/regroup/
python -m pytest -q                 # tất cả phải pass
```

`data/` không nằm trong git. Mọi người chạy `prepare_data.py` sẽ ra **cùng một split**, kể cả
trên Windows và trên Kaggle (Linux). Khi nhập kết quả, script tự kiểm lại điều này.

## 3. Chạy một thí nghiệm trên Kaggle

### Chuẩn bị tài khoản (làm một lần)

1. **Kaggle:** xác minh số điện thoại ở kaggle.com → Settings → *Phone verification*. Chưa xác
   minh thì Kaggle không cho bật GPU và Internet.
2. **Hugging Face:** tạo token loại **Write** ở huggingface.co → Settings → *Access Tokens*. Token
   này giúp notebook lưu checkpoint ra ngoài phiên Kaggle: phiên bị tắt giữa chừng thì không mất
   kết quả đã train.
3. Không dán token vào code, chat hay commit. Token chỉ để ở Kaggle Secrets, hoặc trong file `.env`
   trên máy (chép từ [.env.example](../.env.example); `.env` đã nằm trong `.gitignore`).

### Mỗi lần chạy

1. **Tạo notebook trên máy.** Code của repo được nhúng sẵn vào notebook, nên Kaggle không cần
   truy cập git:

   ```bash
   # Mỗi job là một cặp (thí nghiệm, seed). 2 GPU chạy song song, job sau chờ GPU rảnh.
   python scripts/kaggle_manual.py notebook e03_yolo11s --seeds 1 2 --name e03_seeds
   # -> build/kaggle/manual/brandeye_e03_seeds.ipynb
   ```

   Lệnh nhận nhiều thí nghiệm một lúc (`notebook e03_yolo11s e04_yolo26s --seeds 0`), miễn là cùng
   một cách chia split. `--seeds` áp dụng cho **mọi** thí nghiệm trong lệnh.

2. **Đưa lên Kaggle:** kaggle.com → **Create → New Notebook** → **File → Import Notebook** → chọn
   file `.ipynb` vừa tạo.
3. **Cài đặt ở panel bên phải:**
   - **Accelerator:** GPU T4 x2.
   - **Internet:** On.
   - **Add-ons → Secrets:** thêm label `HF_TOKEN`, dán token Write, rồi **tick bật** cho notebook.
4. **Bấm Run All.** Ô 1 in ra `Checkpoint đẩy lên https://huggingface.co/<bạn>/brandeye-runs`.
   Nếu thấy `CẢNH BÁO: không giữ checkpoint...` thì kiểm lại secret. Ô 3 in tiến độ mỗi phút: epoch,
   loss, mAP của từng job.
   - Bản s mất khoảng 25–40 phút cho mỗi job; bản n khoảng 15–25 phút.
   - Giữ tab mở và đừng để máy ngủ.
   - **Phiên bị tắt thì mở lại notebook và Run All:** job đã xong được bỏ qua, job dở train tiếp
     từ checkpoint gần nhất (mất tối đa 5 epoch).
   - *Save Version → Save & Run All* chạy nền, không cần giữ tab, nhưng có thể phải chờ GPU rất lâu.
5. **Tải kết quả về.** Ô cuối in `Đã ghi /kaggle/working/brandeye_outputs.zip`. Tải file này ở
   panel *Output*, rồi chạy:

   ```bash
   python scripts/kaggle_manual.py import "C:/Users/<bạn>/Downloads/brandeye_outputs.zip"
   # hoặc lấy thẳng từ Hub nếu đã có HF_TOKEN trong .env:
   python scripts/kaggle_manual.py import --hub <bạn_trên_hf>/brandeye-runs --name e03_seeds
   python scripts/compare_runs.py
   ```

   Kết quả được gộp vào `runs/<thí_nghiệm>/` và `reports/results.csv`.

### Phân tích trước khi chọn bước tiếp

Không chọn bước tiếp chỉ dựa vào mAP tổng. Với mỗi run mới:

```bash
python scripts/analyze_run.py e03_yolo11s --split val --device cpu    # ~1-2 phút
python scripts/analyze_run.py e03_yolo11s --split train --device cpu  # so khoảng cách train-valid
```

Script ghi `reports/analysis/<run>_<split>/gt.csv` và `preds.csv`: mỗi logo được tìm đúng, sai hãng,
khung lệch hay bị sót, chia theo kích thước nhỏ / vừa / lớn. Đối chiếu với kỳ vọng đã ghi trước khi
chạy trong [experiment_plan.md](experiment_plan.md), rồi ghi một dòng vào nhật ký ở cuối file đó.

Trên máy yếu, giới hạn số luồng để máy không bị lag: đặt `OMP_NUM_THREADS=4` trước lệnh.

## 4. Thêm một thí nghiệm mới

Tạo `configs/experiments/eXX_<tên>.yaml`. File chỉ ghi phần **khác** so với cha:

```yaml
# Vì sao thử: bằng chứng nào từ lần phân tích trước dẫn tới thí nghiệm này.
parent: e01_baseline
hypothesis: "Câu giả thuyết, đo được"
model: yolo11s.pt        # chỉ ghi nếu đổi
train:
  close_mosaic: 30       # chỉ ghi tham số được đổi
```

- **Mỗi thí nghiệm đổi một thứ.** Đổi hai thứ cùng lúc thì không biết thứ nào có tác dụng.
- **Ghi kỳ vọng trước khi chạy** vào bảng bậc thí nghiệm trong `experiment_plan.md`, ví dụ "logo
  nhỏ tìm đúng > 74%". Viết sau khi đã thấy kết quả thì dễ tự lừa mình.
- **Kiểm nhanh trên máy trước khi đẩy:**
  `python scripts/train.py eXX_<tên> --set epochs=1 fraction=0.05 imgsz=320 --device cpu`.
  Run có `--set` được đặt tên riêng, không đè lên kết quả chính thức; xoá thư mục run thử sau đó.
- Thắng thật (Δ ≥ 0,02, hoặc nhiều seed cho trung bình cao hơn) thì đổi `parent` của các bậc sau
  sang bản thắng.

## 5. Làm việc chung trên git

- **Trước khi nhập kết quả, `git pull`.** Sau khi nhập, commit `runs/<thí_nghiệm>/`,
  `reports/results.csv`, `reports/results.md` và dòng nhật ký trong `experiment_plan.md`. Nếu
  `results.csv` bị conflict thì giữ dòng của cả hai bên, vì mỗi dòng là một lần chạy.
- **Phân công trước để hai người không chạy cùng một cặp (thí nghiệm, seed):** tên run trùng
  nhau sẽ đè lên nhau.
- **Git chỉ giữ phần nhỏ của mỗi run:** `experiment.json`, `results.csv`, `args.yaml`,
  `results.svg` và `weights/best.pt` (5 MB cho bản n, 19 MB cho bản s). Như vậy đủ để phân tích và
  đánh giá lại mà không phải train lại. `last.pt` và ảnh batch không vào git; nếu cần thì lấy trong
  file zip hoặc trên repo Hub của người đã chạy.
- **Không commit `.env`** hay bất kỳ file nào chứa token. Mọi biến thể `.env*`, trừ `.env.example`,
  đều đã bị `.gitignore` chặn.
- Chỉ đụng tới tập **test** một lần, ở cuối, cho bản chốt:
  `python scripts/evaluate.py <bản_chốt> --split test`.
