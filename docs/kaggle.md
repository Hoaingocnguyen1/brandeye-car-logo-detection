# Chạy thí nghiệm trên GPU Kaggle từ terminal VS Code

`scripts/kaggle_job.py` đóng gói code của repo vào một script Kaggle, đẩy lên chạy với GPU T4,
rồi kéo kết quả về `runs/` và `reports/results.csv` ở máy. Không cần GitHub và không cần mở
trình duyệt, trừ lần đăng nhập đầu.

## Chuẩn bị (một lần)

1. **Xác minh số điện thoại** trên Kaggle: kaggle.com → avatar → Settings → *Phone
   verification*. Chưa xác minh thì Kaggle không cho bật GPU và Internet, lệnh push sẽ bị từ chối.
2. Mở terminal trong VS Code, kích hoạt env và đăng nhập:

   ```powershell
   conda activate dl        # hoặc gọi thẳng ...\miniconda3\envs\dl\python.exe
   cd D:\CV\Deeplearning
   kaggle auth login        # mở trình duyệt để đăng nhập; thông tin đăng nhập được lưu lại
   ```

   Hoặc **dùng file `.env`** (không cần đăng nhập qua trình duyệt): tạo token ở
   kaggle.com/settings → *API* → *Generate New Token* (dạng `KGAT_...`), chép `.env.example`
   thành `.env` ở gốc repo và điền `KAGGLE_API_TOKEN=KGAT_...`. `kaggle_job.py` tự nạp file này.
   `.env` đã nằm trong `.gitignore`; **không** commit hay gửi file này cho người khác.
3. Kiểm tra: `kaggle kernels list --mine` chạy không báo lỗi là được.

## Mỗi thí nghiệm

```powershell
python scripts/kaggle_job.py push e01_baseline            # đẩy lên, chạy ngay trên T4
python scripts/kaggle_job.py status e01_baseline          # queued / running / complete / error
kaggle kernels logs <username>/brandeye-e01-baseline      # xem log đang chạy
python scripts/kaggle_job.py pull e01_baseline --wait     # chờ xong, tải về, gộp kết quả
python scripts/compare_runs.py                            # bảng so sánh
```

- Cùng tham số với `train.py`: `--seed 1` để đo mức nhiễu, `--set epochs=50` để thử nhanh
  (run có `--set` được đặt tên riêng, không đè lên kết quả chính thức).
- Mỗi run là một kernel **private** tên `brandeye-<thí_nghiệm>`. Đẩy lại cùng thí nghiệm thì tạo
  version mới của kernel đó; `pull` lấy version mới nhất.
- Kaggle cho **tối đa 2 phiên GPU cùng lúc** (đang chạy hoặc đang xếp hàng). Đẩy job thứ 3 bị từ
  chối với lỗi *"Maximum batch GPU session count of 2 reached"*: chờ một job xong rồi đẩy lại.
  Sau khi đẩy, job có thể xếp hàng (`queued`) vài chục phút trước khi được cấp GPU.
- `python scripts/kaggle_job.py build e01_baseline` chỉ tạo `build/kaggle/brandeye-e01-baseline/`
  (`run.py` + `kernel-metadata.json`) để xem trước, không cần đăng nhập.

## Trên Kaggle diễn ra gì

1. Giải nén code vào `/tmp/brandeye`, cài `ultralytics` **cùng phiên bản với máy** (torch có sẵn).
2. `download_data.py` → `prepare_data.py --split-mode <data của thí nghiệm>` → `train.py
   <thí_nghiệm> --device 0` → `evaluate.py <run> --split val`.
3. Nén `runs/` và `reports/` thành `brandeye_outputs.zip` trong `/kaggle/working`, kể cả khi lỗi
   giữa chừng (để còn xem log và đồ thị).

`pull` tải file zip và log về, chép `runs/<run>/` và `reports/eval/`, rồi gộp dòng kết quả vào
`reports/results.csv`. Cột `weights` được đổi sang đường dẫn ở máy, cột `trained_on` ghi `kaggle`.
Log nằm ở `build/kaggle/logs/`.

## Giới hạn của Kaggle

- Khoảng 30 giờ GPU mỗi tuần (xem ở kaggle.com → Settings); một phiên GPU tối đa 12 giờ.
- GPU là T4 x2, script chỉ dùng 1 card (`--device 0`). Một epoch YOLO11n ở ảnh 640 mất vài
  chục giây; `e05_imgsz_960` với YOLO11s lâu hơn nhiều lần.
- Lỗi thường gặp:
  - *"Phone verification required"*: làm bước 1.
  - Kernel `error` ngay đầu: xem log (`kaggle kernels logs ...` hoặc `build/kaggle/logs/`).
  - Cài thư viện lỗi do mất Internet: kiểm tra lại bước 1.

## Khi job chạy nền bị kẹt `queued`: chạy tay trên web

Ngày 2026-12-28, các job GPU chạy nền nằm `queued` hơn 1 giờ, kể cả job thử nhỏ nhất; job CPU
thì chạy ngay. Khi đó chạy tay trên web (phiên tương tác thường được cấp GPU ngay):

1. Tạo notebook tự chứa (code repo nhúng sẵn):

   ```powershell
   python scripts/kaggle_manual.py notebook e01_baseline --seeds 0 1 2
   # -> build/kaggle/manual/brandeye_e01_baseline.ipynb
   # Nhiều thí nghiệm trong một notebook (cùng split): mỗi GPU một job, job sau chờ GPU rảnh
   python scripts/kaggle_manual.py notebook e06a_close_mosaic30 e06b_geometric --seeds 0 --name aug
   ```

2. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → chọn file `.ipynb` trên.
3. Panel bên phải: **Accelerator → GPU T4 x2**, **Internet → On**. Nút Internet mờ hoặc tắt
   thì pip báo `Failed to resolve 'pypi.org'`: cần xác minh số điện thoại ở kaggle.com/settings.
   *(Tuỳ chọn)* **Add-ons → Secrets** → thêm label `HF_TOKEN` (token đọc của Hugging Face) và
   tick bật cho notebook: ô 1 tự nạp để tải dữ liệu nhanh hơn; không có thì tải ẩn danh.
4. **Run All**, giữ tab mở. Ô 3 in tiến độ mỗi phút cho từng seed: epoch đang chạy, loss
   train/val và P/R/mAP50/mAP50-95 trên valid của epoch vừa xong, mAP50-95 tốt nhất tới lúc đó.
   2 seed chạy song song trên 2 GPU, seed thứ 3 chạy khi có GPU rảnh. Log đầy đủ từng epoch nằm
   trong `logs/seed<N>.log` và `runs/<run>/results.csv` của file zip.
5. Ô 4 in `Đã ghi /kaggle/working/brandeye_outputs.zip` → tải file đó về (panel *Output* hoặc
   link ở cuối ô), rồi:

   ```powershell
   python scripts/kaggle_manual.py import C:\Users\<bạn>\Downloads\brandeye_outputs.zip
   python scripts/compare_runs.py
   ```

## Phiên bị tắt giữa chừng: giữ checkpoint trên Hugging Face Hub

ultralytics lưu `weights/last.pt` sau mỗi epoch, nhưng trên Kaggle file đó nằm trong ổ của phiên
và mất khi phiên tắt (đóng tab, máy ngủ, hết 12 giờ). Notebook do `kaggle_manual.py` sinh ra giữ
checkpoint ở ngoài phiên, trên một repo model **riêng tư** `<user_hf>/brandeye-runs`:

1. huggingface.co → *Settings → Access Tokens → Create new token* → loại **Write**.
2. Trong notebook Kaggle: *Add-ons → Secrets* → label `HF_TOKEN`, dán token, **tick bật** cho
   notebook.
3. Run All. Cứ 5 epoch (`--sync-every`) mỗi job đẩy `last.pt` + `results.csv` lên repo. Không
   đẩy mỗi epoch vì Hub giới hạn ~128 commit/giờ/repo.
4. Phiên bị tắt → mở lại notebook → Run All. Ô 3 tải trạng thái từ Hub: job đã xong được bỏ qua,
   job dở chạy `train.py --resume` từ checkpoint gần nhất (mất tối đa 4 epoch).
5. Cuối notebook, zip kết quả được đẩy lên `outputs/<tên_notebook>.zip` và lịch sử repo được gộp
   lại (xoá các bản `last.pt` cũ). Có `HF_TOKEN=hf_...` trong `.env` thì lấy kết quả không cần
   mở Kaggle:

   ```powershell
   python scripts/kaggle_manual.py import --hub <user_hf>/brandeye-runs --name aug_round1
   ```

Đã kiểm tra trên máy: ngắt một lượt train sau epoch 1–2 rồi chạy lại → ultralytics train tiếp đúng
epoch; mô phỏng cả notebook với Hub giả → job xong được bỏ qua, job dở train tiếp, zip được đẩy.
Phần gọi Hub thật chỉ chạy được trên Kaggle với token của bạn.
