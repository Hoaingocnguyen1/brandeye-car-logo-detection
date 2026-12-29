"""Huấn luyện một thí nghiệm trong `configs/experiments/` và ghi kết quả vào bảng chung.

Kết quả:
    - `runs/<tên>/`: weights (best.pt, last.pt), đồ thị loss/mAP, confusion matrix của ultralytics.
    - `runs/<tên>/experiment.json`: cấu hình đã gộp + chỉ số trên tập valid.
    - Một dòng thêm vào `reports/results.csv` (xem bằng `scripts/compare_runs.py`).

Chạy:
    python scripts/train.py e01_baseline
    python scripts/train.py e00_smoke                       # thử pipeline trên CPU, ~vài phút
    python scripts/train.py e02_no_flip --device 0          # GPU số 0
    python scripts/train.py e01_baseline --set epochs=5 batch=8   # ghi đè nhanh, KHÔNG nên
                                                                  # dùng cho kết quả chính thức
    python scripts/train.py e06b_geometric --resume       # train tiếp từ weights/last.pt
    python scripts/train.py e06b_geometric --hub-repo user/brandeye-runs   # đẩy checkpoint lên HF

Train tiếp (`--resume`): ultralytics nạp lại trọng số, optimizer, epoch từ `last.pt` (lưu sau mỗi
epoch) rồi chạy nốt các epoch còn lại. Dùng khi phiên Kaggle bị tắt giữa chừng; checkpoint được
giữ ngoài phiên nhờ `--hub-repo` (xem `brandeye/hub_sync.py`).
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from ultralytics import YOLO

from brandeye.experiments import load_experiment, parse_overrides, run_name_for
from brandeye.hub_sync import HubSync, make_sync_callback
from brandeye.paths import RESULTS_CSV, RUNS_DIR, dataset_yaml, setup_logging

logger = logging.getLogger(__name__)

# Giữ cố định cho mọi thí nghiệm để chênh lệch kết quả đến từ thay đổi cấu hình, không phải
# từ may rủi khởi tạo. Muốn đo độ dao động thì chạy lại cùng thí nghiệm với --seed khác.
DEFAULT_SEED = 0

METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
}


def append_result(row: dict, csv_path: Path) -> None:
    """Thêm một dòng vào bảng kết quả chung (tạo file nếu chưa có)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if csv_path.exists():
        new = pd.concat([pd.read_csv(csv_path), new], ignore_index=True)
    new.to_csv(csv_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help="Tên thí nghiệm, ví dụ e01_baseline")
    parser.add_argument(
        "--data", type=Path, default=None, help="Ghi đè dataset.yaml (mặc định theo `data:`)"
    )
    parser.add_argument("--device", default=None, help="cpu, 0, 0,1 ... (mặc định: tự chọn)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--resume", action="store_true", help="Train tiếp từ runs/<run>/weights/last.pt nếu có"
    )
    parser.add_argument(
        "--hub-repo", default=None, help="Repo HF riêng tư để đẩy checkpoint (cần HF_TOKEN ghi)"
    )
    parser.add_argument(
        "--sync-every", type=int, default=5, help="Đẩy checkpoint mỗi N epoch (giới hạn commit)"
    )
    parser.add_argument(
        "--cache",
        choices=["disk", "ram"],
        default=None,
        help="Lưu ảnh đã giải mã để dataloader nhanh hơn; không đổi kết quả, không vào tên run",
    )
    args = parser.parse_args()
    setup_logging()

    # 1. Gộp cấu hình: chuỗi parent -> thí nghiệm này -> --set.
    exp = load_experiment(args.experiment)
    data_yaml = args.data or dataset_yaml(exp.data)
    if not data_yaml.exists():
        raise SystemExit(
            f"Chưa có {data_yaml}. Chạy: python scripts/prepare_data.py --split-mode {exp.data}"
        )
    overrides = parse_overrides(args.set)
    train_args = {**exp.train_args, **overrides}
    run_name = run_name_for(exp.name, args.seed, overrides)
    logger.info("Thí nghiệm %s (cha: %s): %s", exp.name, exp.parent, exp.hypothesis)
    logger.info("model=%s, tham số=%s", exp.model, train_args)

    # 2. Huấn luyện. ultralytics tự chọn best.pt theo fitness = 0.1*mAP50 + 0.9*mAP50-95 trên val.
    #    Train tiếp: mọi tham số (epochs, augment, seed...) đọc lại từ last.pt, chỉ đổi device.
    last_pt = RUNS_DIR / run_name / "weights" / "last.pt"
    resumed = args.resume and last_pt.exists()
    model = YOLO(str(last_pt) if resumed else exp.model)
    sync = None
    if args.hub_repo:
        sync = HubSync(args.hub_repo)
        model.add_callback("on_model_save", make_sync_callback(sync, run_name, args.sync_every))
    started = time.time()
    if resumed:
        logger.info("Train tiếp %s từ %s", run_name, last_pt)
        results = model.train(resume=True, data=str(data_yaml), device=args.device)
    else:
        results = model.train(
            data=str(data_yaml),
            project=str(RUNS_DIR),
            name=run_name,
            exist_ok=True,
            seed=args.seed,
            deterministic=True,
            device=args.device,
            # Chỉ là tuỳ chọn chạy (tốc độ), nên không nằm trong train_args của thí nghiệm.
            # "disk" lưu .npy cạnh ảnh và vẫn tất định; "ram" nhanh hơn nhưng ultralytics cảnh
            # báo có thể mất tính tất định.
            cache=args.cache or False,
            **train_args,
        )
    elapsed_minutes = (time.time() - started) / 60

    # 3. Ghi kết quả. Chỉ số ở đây là trên VALID; test chỉ chạm ở cuối bằng evaluate.py.
    metrics = {k: float(results.results_dict[v]) for k, v in METRIC_KEYS.items()}
    save_dir = Path(model.trainer.save_dir)
    record = {
        "experiment": run_name,
        "parent": exp.parent,
        "hypothesis": exp.hypothesis,
        "model": exp.model,
        "data": exp.data,
        "changes": json.dumps(exp.changes, ensure_ascii=False),
        "overrides": json.dumps(overrides, ensure_ascii=False),
        "seed": args.seed,
        "epochs_run": int(model.trainer.epoch) + 1,
        "train_minutes": round(elapsed_minutes, 1),  # train tiếp: chỉ tính phần chạy lần này
        "resumed": resumed,
        "cache": args.cache,
        **{f"val_{k}": round(v, 4) for k, v in metrics.items()},
        "weights": str(save_dir / "weights" / "best.pt"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(save_dir / "experiment.json", "w", encoding="utf-8") as f:
        json.dump({**record, "train_args": train_args}, f, ensure_ascii=False, indent=2)
    append_result(record, RESULTS_CSV)
    if sync is not None:
        try:
            sync.push_run(save_dir, run_name)
        except Exception:  # ranh giới: kết quả đã ghi ở máy, Hub chỉ là bản sao an toàn
            logger.warning("Không đẩy được %s lên Hub", run_name, exc_info=True)

    logger.info(
        "Xong %s sau %.1f phút: val mAP50=%.3f, mAP50-95=%.3f",
        run_name,
        elapsed_minutes,
        metrics["map50"],
        metrics["map50_95"],
    )


if __name__ == "__main__":
    main()
