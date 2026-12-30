# Hướng dẫn cho thành viên nhóm: chạy thí nghiệm trên Kaggle

Tài liệu này dành cho người mới clone repo: hiện đã chạy những gì, kết quả ra sao, và cách tự
chạy một thí nghiệm trên GPU Kaggle rồi đưa kết quả về repo. Chi tiết kỹ thuật về Kaggle nằm ở
[kaggle.md](kaggle.md), kế hoạch và nhật ký thí nghiệm ở [experiment_plan.md](experiment_plan.md).

## 1. Đã chạy những gì (cập nhật 2026-12-30)

Bài toán: phát hiện logo của 33 hãng xe (vị trí và tên hãng) bằng YOLO, trên 1.404 ảnh. Dữ liệu
được chia lại theo nhóm ảnh gần trùng (`regroup`) gồm 1.010 / 197 / 197 ảnh, để ảnh gần giống
nhau không rơi vào cả train lẫn valid.

Cách làm: bắt đầu từ một mốc gốc, mỗi bước chỉ đổi **một thứ**. Mỗi lần chạy là một seed. Mốc gốc
chạy 3 seed và mAP50-95 của nó lệch chuẩn 0,010 giữa các seed, nên một thí nghiệm 1 seed phải
**hơn trung bình của cha ít nhất 0,02** mới được coi là tốt hơn thật.

Chỉ số là mAP50-95 trên tập valid; "±" là lệch chuẩn giữa 3 seed.

**Vòng 1: trên YOLO11n (cha e01)**

| Thí nghiệm | Đổi gì | mAP50-95 | Kết luận |
|---|---|---:|---|
| `e01_baseline` (3 seed) | YOLO11n, tham số mặc định | 0.502 ± 0.010 | Mốc gốc. Overfit (train 0.77, valid 0.50), bỏ sót 17% logo |
| `e05_imgsz_960` | Ảnh vào 960 | 0.484 | Không giúp logo nhỏ, chậm 1,8 lần |
| `e06a_close_mosaic30` | Tắt mosaic ở 30 epoch cuối | 0.501 | Hoà |
| `e06b_geometric` | Xoay, nghiêng, phối cảnh | 0.474 | Kém hơn |
| `e06c_mixup` | Mixup 0.15 | 0.485 | Không giữ (n thiếu sức chứa) |
| `e06d_scale_zoom` | Phóng to nhiều hơn | 0.476 | Kém hơn, logo nhỏ tụt |
| `e08_freeze10` | Đóng băng 10 lớp backbone | 0.478 | Kém hơn, logo nhỏ tụt còn 50% |
| **`e03_yolo11s`** (3 seed) | YOLO11s thay cho n | **0.513 ± 0.005** | Nhận làm cha mới: bỏ sót 13%, logo nhỏ đúng 77% |
| `e04_yolo26s` | YOLO26s | 0.508 | Ngang e03, chậm hơn |

**Vòng 2: trên YOLO11s (cha e03, rồi e11)**

| Thí nghiệm | Đổi gì | mAP50-95 | Kết luận |
|---|---|---:|---|
| `e07_longer_cos` | 200 epoch, cosine LR | 0.502 | Dừng sớm khi LR còn cao: loại |
| `e09_yolo11m` | YOLO11m | 0.516 | Ngang s, chậm 1,8 lần: loại |
| `e10_s_mixup` (3 seed) | Mixup 0.15 | 0.524 ± 0.016 | Tốt hơn e03, thua e11 ở cả 3 seed |
| **`e11_s_mixup30`** (3 seed) | **Mixup 0.3, `patience` 100** | **0.533 ± 0.014** | **Mô hình cuối.** Seed thấp nhất vẫn hơn seed tốt nhất của e03 |
| `e12_yolo26s_mixup30` | YOLO26s + mixup 0.3 | 0.526 | Thua e11 cùng seed (0.548) |
| `e13_s_mixup50` | Mixup 0.5 | 0.511 | Quá mạnh: mixup 0.3 là tốt nhất |

3 seed của e11 gồm `e11_s_mixup30` (seed 0) và `e11b_s_mixup30_nostop_seed1/2`. Bản `b` chỉ khác
là không dừng sớm; seed 0 vốn chạy đủ 100 epoch nên kết quả như nhau (train trên Kaggle tất định:
chạy lại cùng seed ra đúng cùng con số).

**Kết quả trên tập test** (chấm một lần, sau khi đã chốt bằng valid; trung bình 3 seed):

| Mô hình | mAP50-95 test | mAP50 test |
|---|---:|---:|
| e01 YOLO11n | 0.455 ± 0.006 | 0.753 |
| e03 YOLO11s | 0.461 ± 0.016 | 0.750 |
| **e11 YOLO11s + mixup 0.3** | **0.479 ± 0.015** | **0.790** |

Ba kết luận chính:
- **Augment chỉ có ích khi mô hình đủ sức chứa.** Mixup không giúp YOLO11n nhưng là phần tăng
  chính của YOLO11s. Riêng n → s chỉ +0.006 trên test.
- **Mỗi bước phải xác nhận bằng 3 seed.** e10 seed 0 đạt 0.541 nhưng trung bình 3 seed chỉ 0.524.
- **Không tiếp tục chỉnh dựa trên tập test** — test đã dùng để báo cáo, chỉnh tiếp là mất khách
  quan. Muốn cải thiện thêm thì so trên valid như trước và chỉ chấm test lại cho bản chốt mới.

**Muốn cải thiện tiếp:** logo nhỏ là điểm yếu lớn nhất (70% số box bị sót trên test). Các
hướng có thể thử, kèm bằng chứng và cách đo: [huong_xu_ly_logo_nho.md](huong_xu_ly_logo_nho.md).

**Bản trọng số dùng:** `runs/e11_s_mixup30/weights/best.pt` (valid 0.548, test 0.491). Trong git
chỉ giữ `best.pt` của mô hình cuối, các bản dùng để chấm test (e01, e03, e11 × 3 seed) và các run
cũ; trọng số của run bị loại sau này không đưa lên (tái tạo được bằng config + seed).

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

   Lệnh nhận nhiều thí nghiệm một lúc, miễn là chúng cùng một cách chia split. `--seeds` áp dụng
   cho các thí nghiệm không ghi seed riêng. Muốn mỗi thí nghiệm một bộ seed khác nhau thì ghi
   `tên:seed,seed`, ví dụ `notebook e03_yolo11s:1,2 e04_yolo26s:0 --name s_confirm`.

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
  `results.svg` và `weights/best.pt` (5 MB cho bản n, 19 MB cho bản s) — `best.pt` chỉ cho bản chốt
  và các bản dùng để so trên test; run bị loại thêm dòng vào `.gitignore`. Như vậy đủ để phân tích và
  đánh giá lại mà không phải train lại. `last.pt` và ảnh batch không vào git; nếu cần thì lấy trong
  file zip hoặc trên repo Hub của người đã chạy.
- **Không commit `.env`** hay bất kỳ file nào chứa token. Mọi biến thể `.env*`, trừ `.env.example`,
  đều đã bị `.gitignore` chặn.
- Tập **test** đã chấm một lần (2026-12-30) cho e01, e03, e11. Chỉ chấm lại khi có bản chốt mới
  (đã thắng trên valid với 3 seed):
  `python scripts/evaluate.py <bản_chốt> --split test`.
