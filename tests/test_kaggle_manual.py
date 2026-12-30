"""Test các ô code sinh ra trong notebook chạy tay trên Kaggle (`scripts/kaggle_manual.py`).

Bảo vệ:
    - Template ô code dùng `str.format`: quên nhân đôi `{}` là notebook vỡ cú pháp trên Kaggle,
      chỉ lộ ra sau khi đã chờ cài thư viện + tải dữ liệu.
    - Dòng tiến độ mỗi phút đọc đúng loss train / metric val từ `results.csv` của ultralytics,
      và không làm sập vòng train khi file chưa có hoặc đang ghi dở.

Chạy:
    python -m pytest -q tests/test_kaggle_manual.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kaggle_manual import (  # noqa: E402
    DATA_CELL,
    EVAL_CELL,
    SETUP_CELL,
    TRAIN_CELL,
    parse_job_specs,
)

FMT = {
    "jobs": [("e01_baseline", 0), ("e06b_geometric", 0)],
    "notebook_name": "aug_round1",
    "sync_every": 5,
    "cache": "disk",
    "split_mode": "regroup",
    "ultralytics_version": "8.4.264",
    "payload": "",
    "output_zip": "brandeye_outputs.zip",
}

# Header đúng như ultralytics 8.4 ghi (`BaseTrainer.save_metrics`).
RESULTS_HEADER = (
    "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),"
    "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,"
    "val/dfl_loss,lr/pg0,lr/pg1,lr/pg2"
)


def _load_epoch_status(repo: Path):
    """Chạy phần định nghĩa hàm của ô train (trước vòng `while`) và trả về `epoch_status`."""
    cell = TRAIN_CELL.format(**FMT)
    namespace = {"REPO": repo, "JOBS": FMT["jobs"], "sys": sys}
    exec(cell.split("while pending or running:")[0], namespace)
    return namespace["epoch_status"]


def test_cac_o_code_dung_cu_phap_sau_khi_format():
    for template in (SETUP_CELL, DATA_CELL, TRAIN_CELL, EVAL_CELL):
        compile(template.format(**FMT), "<cell>", "exec")


def test_tien_do_doc_loss_va_map_tu_results_csv(tmp_path):
    log = tmp_path / "seed1.log"
    log.write_text("      3/100      2.31G      1.234      2.345", encoding="utf-8")
    run_dir = tmp_path / "runs" / "e01_baseline_seed1"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        RESULTS_HEADER + "\n"
        "1,30,1.5,3.0,1.2,0.4,0.3,0.35,0.20,1.6,3.1,1.3,0.01,0.01,0.01\n"
        "2,60,1.4,2.8,1.1,0.5,0.4,0.45,0.30,1.5,2.9,1.2,0.01,0.01,0.01\n",
        encoding="utf-8",
    )

    status = _load_epoch_status(tmp_path)("e01_baseline_seed1", log)

    assert status.startswith("epoch 3/100 | best mAP50-95 0.300 @ep 2")
    assert "ep 2 train box 1.400 cls 2.800 dfl 1.100" in status
    assert "mAP50 0.450 mAP50-95 0.300" in status


def test_tien_do_khong_sap_khi_results_csv_chua_co_hoac_ghi_do(tmp_path):
    log = tmp_path / "seed0.log"
    log.write_text("", encoding="utf-8")
    epoch_status = _load_epoch_status(tmp_path)
    assert epoch_status("e01_baseline", log) == "đang khởi động"

    run_dir = tmp_path / "runs" / "e01_baseline"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(RESULTS_HEADER + "\n1,30,1.5,3.0", encoding="utf-8")
    assert epoch_status("e01_baseline", log) == "đang khởi động"


def test_seed_rieng_cho_tung_thi_nghiem():
    jobs = parse_job_specs(["e03_yolo11s:1,2", "e04_yolo26s"], default_seeds=[0])
    assert jobs == [("e03_yolo11s", 1), ("e03_yolo11s", 2), ("e04_yolo26s", 0)]


def test_seed_sai_dinh_dang_thi_bao_loi():
    with pytest.raises(SystemExit):
        parse_job_specs(["e03_yolo11s:x"], default_seeds=[0])
