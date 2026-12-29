"""Đánh giá weights của một thí nghiệm, kèm AP từng lớp, trên valid hoặc test.

Quy tắc: chọn hướng/siêu tham số CHỈ dựa trên valid. Tập test chạy một lần ở cuối cho
(các) mô hình đã chốt; nếu nhìn test rồi quay lại chỉnh thì test thành valid thứ hai và con số
báo cáo không còn khách quan.

Kết quả ghi vào `reports/eval/<thí_nghiệm>_<split>/`:
    - `per_class.csv`: số box thật, AP50, AP50-95 của từng lớp (sắp từ thấp lên cao).
    - `metrics.json`: P, R, mAP50, mAP50-95 tổng.
    - Ảnh confusion matrix, PR curve do ultralytics vẽ.

Chạy:
    python scripts/evaluate.py e02_no_flip                 # trên valid
    python scripts/evaluate.py e05_yolo11s --split test    # chốt cuối
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from ultralytics import YOLO

from brandeye.paths import (
    DEFAULT_SPLIT_MODE,
    REPORTS_DIR,
    RUNS_DIR,
    dataset_yaml,
    setup_logging,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help="Tên thư mục trong runs/")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--weights", type=Path, default=None, help="Mặc định runs/<exp>/weights/best.pt"
    )
    parser.add_argument(
        "--data", type=Path, default=None, help="Mặc định: cách chia split lúc train của run này"
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Mặc định: imgsz lúc train")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    setup_logging()

    weights = args.weights or RUNS_DIR / args.experiment / "weights" / "best.pt"
    # Đánh giá trên đúng cách chia split đã dùng lúc train, nếu không sẽ lẫn ảnh train vào val.
    run_info = RUNS_DIR / args.experiment / "experiment.json"
    split_mode = DEFAULT_SPLIT_MODE
    if run_info.exists():
        split_mode = json.loads(run_info.read_text(encoding="utf-8")).get("data", split_mode)
    data_yaml = args.data or dataset_yaml(split_mode)
    out_dir = REPORTS_DIR / "eval" / f"{args.experiment}_{args.split}"
    if args.split == "test":
        logger.warning("Đang chạy trên TEST. Đừng dùng kết quả này để chọn tiếp siêu tham số.")

    # 1. Chạy val của ultralytics; conf thấp (mặc định 0.001) để tính mAP đúng chuẩn.
    model = YOLO(str(weights))
    val_kwargs = {"imgsz": args.imgsz} if args.imgsz else {}
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        device=args.device,
        plots=True,
        **val_kwargs,
    )

    # 2. AP từng lớp. `ap_class_index` chỉ gồm lớp có box thật trong split này.
    names = model.names
    n_true = pd.Series(metrics.nt_per_class if hasattr(metrics, "nt_per_class") else None)
    per_class = pd.DataFrame({
        "class_id": metrics.ap_class_index,
        "class_name": [names[i] for i in metrics.ap_class_index],
        "ap50": metrics.box.ap50,
        "ap50_95": metrics.box.ap,
    })
    if not n_true.empty:
        per_class["n_boxes"] = [int(n_true[i]) for i in metrics.ap_class_index]
    per_class = per_class.sort_values("ap50_95").round(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_class.to_csv(out_dir / "per_class.csv", index=False)

    summary = {
        "experiment": args.experiment,
        "split": args.split,
        "weights": str(weights),
        "data": str(data_yaml),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("%s", summary)
    logger.info("5 lớp yếu nhất:\n%s", per_class.head(5).to_string(index=False))
    logger.info("Báo cáo: %s", out_dir)


if __name__ == "__main__":
    main()
