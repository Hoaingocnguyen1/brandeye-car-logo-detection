"""Phân tích lỗi của một run: mỗi box nhãn được tìm đúng, sai hãng, lệch khung hay bỏ sót.

Dùng sau mỗi bậc thí nghiệm để chọn bậc tiếp theo theo bằng chứng (xem
`notebooks/03_analyze_e01.ipynb`): loại lỗi nào chiếm nhiều nhất thì thí nghiệm nhắm vào lỗi
đó được ưu tiên.

Kết quả ghi vào `reports/analysis/<run>_<split>[_imgsz<N>]/`:
    - `gt.csv`: một dòng mỗi box nhãn — outcome, IoU, conf, kích thước, trần recall.
    - `preds.csv`: một dòng mỗi dự đoán có conf >= --conf — outcome, lớp, conf.

Chạy (CPU được, ~1 phút cho 197 ảnh valid):
    python scripts/analyze_run.py e01_baseline
    python scripts/analyze_run.py e01_baseline --imgsz 960   # thử suy luận ảnh to hơn
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ultralytics import YOLO

from brandeye.analysis import analyze_split
from brandeye.dataset import list_images, load_class_names
from brandeye.paths import DEFAULT_SPLIT_MODE, REPORTS_DIR, RUNS_DIR, processed_dir, setup_logging

logger = logging.getLogger(__name__)

SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="Tên thư mục trong runs/")
    parser.add_argument("--split", choices=list(SPLIT_DIRS), default="val")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng để phân loại lỗi")
    parser.add_argument("--imgsz", type=int, default=None, help="Mặc định: imgsz lúc train")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    setup_logging()

    # 1. Lấy cách chia split + imgsz lúc train của run, để phân tích đúng dữ liệu nó được đánh giá.
    info = json.loads((RUNS_DIR / args.run / "experiment.json").read_text(encoding="utf-8"))
    split_mode = info.get("data", DEFAULT_SPLIT_MODE)
    train_imgsz = info.get("train_args", {}).get("imgsz", 640)
    imgsz = args.imgsz or train_imgsz
    data_root = processed_dir(split_mode)
    class_names = load_class_names(data_root / "dataset.yaml", fix_names=False)

    # 2. Dự đoán + ghép với nhãn.
    images = list_images(data_root / SPLIT_DIRS[args.split])
    model = YOLO(str(RUNS_DIR / args.run / "weights" / "best.pt"))
    gt, preds = analyze_split(model, images, class_names, imgsz, args.conf, args.device)

    # 3. Ghi kết quả.
    suffix = f"_imgsz{imgsz}" if imgsz != train_imgsz else ""
    out_dir = REPORTS_DIR / "analysis" / f"{args.run}_{args.split}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    gt.to_csv(out_dir / "gt.csv", index=False)
    preds.to_csv(out_dir / "preds.csv", index=False)
    logger.info(
        "%s: %d box nhãn, %d dự đoán (conf >= %.2f) -> %s\n%s",
        args.run,
        len(gt),
        len(preds),
        args.conf,
        out_dir,
        gt["outcome"].value_counts(normalize=True).round(3).to_string(),
    )


if __name__ == "__main__":
    main()
